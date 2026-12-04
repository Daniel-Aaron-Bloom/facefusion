//! ONNX Runtime session cache. Loading happens on blocking threads and never touches the UI path.

use crate::{
    cache::Cache,
    coreml::{self, Setup, Verdicts},
    onnx_init,
    options::{ExecutionProvider, FileKey, Size},
    registry::Unit,
    residency::{
        self, Claim, Memory, MemoryProbe, NvidiaSmi, Resident, Turn, Turns, is_out_of_memory,
    },
    tensorrt::{Level, Tracker},
    unit_id::UnitId,
};
use anyhow::{Context, Result, bail};
use crossbeam_channel::{Receiver, Sender, unbounded};
use ort::{
    environment::Environment,
    ep,
    session::{
        Session, SessionInputValue,
        builder::{AutoDevicePolicy, SessionBuilder},
    },
    value::{Tensor, TensorElementType},
};
use parking_lot::{Mutex, RwLock};
use safe_manually_drop::{DropManually, SafeManuallyDrop};
use std::{
    collections::HashMap,
    ops::{Deref, DerefMut},
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
};

/// Two copies already take most of the speed-up (measured on a 270-frame swap: 6.8 s with one session and 4.5 s with
/// two at 8 threads; four copies gained a further 0.2 s), and every copy holds the model's weights again.
pub const MAX_COPIES: usize = 2;

/// Several identical sessions of one model file. One session runs one inference at a time, so frames processed by
/// different worker threads would queue behind each other; with a few copies they run side by side.
///
/// The sessions wait in a channel: [`SessionPool::lock`] takes the one that has been free longest, or blocks until one
/// comes back, and dropping the [`Checkout`] puts it back.
pub struct SessionPool {
    free: Receiver<Session>,
    returned: Sender<Session>,
    /// What the model declares as inputs, read once when it was loaded (every copy has the same ones).
    inputs: Vec<DeclaredInput>,
}

/// One input a model declares.
struct DeclaredInput {
    name: String,
    /// `None` when it is not a tensor; dynamic dimensions are negative.
    shape: Option<Vec<i64>>,
}

/// A session taken from its pool for as long as this is held; dropping it puts the session back.
pub struct Checkout {
    held: SafeManuallyDrop<Held, Self>,
}

/// What a checkout owns: the session and the way home.
struct Held {
    session: Session,
    home: Sender<Session>,
}

impl DropManually<Held> for Checkout {
    fn drop_manually(Held { session, home }: Held) {
        // The pool holds its own receiver while it lives; once it is gone nobody needs the session back.
        let _ = home.send(session);
    }
}

impl SessionPool {
    fn new(sessions: Vec<Session>) -> Self {
        let inputs = sessions
            .first()
            .map(|s| {
                s.inputs()
                    .iter()
                    .map(|i| DeclaredInput {
                        name: i.name().to_string(),
                        shape: i.dtype().tensor_shape().map(|s| s.to_vec()),
                    })
                    .collect()
            })
            .unwrap_or_default();
        let (returned, free) = unbounded();
        for session in sessions {
            let _ = returned.send(session);
        }
        Self {
            free,
            returned,
            inputs,
        }
    }

    /// Whether the model takes an input called `name`. (Models of one family differ in what they accept.) Needs no
    /// session, so it never waits for a running inference.
    pub fn has_input(&self, name: &str) -> bool {
        self.inputs.iter().any(|i| i.name == name)
    }

    /// Declared shape of the input `name`; dynamic dimensions are negative. `None` if there is no such tensor input.
    pub fn input_shape(&self, name: &str) -> Option<&[i64]> {
        self.inputs
            .iter()
            .find(|i| i.name == name)?
            .shape
            .as_deref()
    }

    pub fn lock(&self) -> Checkout {
        // The pool holds a sender itself, so the channel cannot be disconnected while it lives.
        let session = self.free.recv().expect("the pool keeps its own sender");
        Checkout {
            held: SafeManuallyDrop::new(Held {
                session,
                home: self.returned.clone(),
            }),
        }
    }
}

impl Deref for Checkout {
    type Target = Session;

    fn deref(&self) -> &Session {
        &self.held.session
    }
}

impl DerefMut for Checkout {
    fn deref_mut(&mut self) -> &mut Session {
        &mut self.held.session
    }
}

pub type SharedSession = Arc<SessionPool>;

pub use crate::providers::{available as available_providers, default_providers};

/// The providers sessions are built with (the settings' `execution_providers`, normalised) and their device.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Selection {
    providers: Vec<ExecutionProvider>,
    device_id: u32,
}

pub struct Engine {
    env: Environment,
    /// Where CoreML keeps compiled models between runs (compiling can take seconds per model).
    cache_dir: PathBuf,
    /// Pin every model to the CPU provider (debugging, exact comparisons).
    cpu_only: bool,
    /// The models that are loaded. By unit, then by the key of the file in it: nested, so that a lookup (per frame, per
    /// model) allocates nothing.
    sessions: RwLock<HashMap<UnitId, InUse>>,
    /// How to load every model that was loaded since it was last freed on purpose, so that one that gave way to
    /// another (see [`Engine::make_room`]) comes back by itself when it is asked for.
    recipes: RwLock<HashMap<UnitId, Recipe>>,
    /// Counts uses, for telling which model was used last.
    clock: AtomicU64,
    /// Held while a dropped model is loaded again: one at a time, and the second one that wants the same model finds it back.
    paging: Mutex<()>,
    /// Held while deciding what gives way for a load, so that two loads do not count on the same room.
    room: Mutex<()>,
    /// Under a limit, loads take turns from the start of the build to the install.
    turns: Arc<Turns>,
    memory: Memory,
    /// Weights read straight out of model files (see [`Engine::last_initializer`]).
    initializers: Cache<PathBuf, Arc<onnx_init::Tensor>>,
    selected: RwLock<Selection>,
    /// Which TensorRT engines exist and which models were used before.
    tensorrt: Tracker,
    /// How CoreML runs the model files the tuner has tried.
    coreml: Verdicts,
    /// The program that runs CoreML trials (see [`coreml::run_trials`]); without one, nothing is tuned.
    tuner: Option<PathBuf>,
}

/// A loaded unit: its sessions, and what it takes of the device's memory (as far as is known, see
/// [`residency::estimate`]; 0 for a model that runs on the CPU).
struct InUse {
    files: HashMap<FileKey, SharedSession>,
    bytes: u64,
    last_used: AtomicU64,
}

impl InUse {
    /// Nothing is running on any of its sessions (a running inference holds a clone of the pool).
    fn is_idle(&self) -> bool {
        self.files.values().all(|pool| Arc::strong_count(pool) == 1)
    }
}

/// What [`Engine::make_room`] decided.
struct Room {
    turn: Option<Turn>,
    claim: Option<Claim>,
    /// How many sessions of each file to build.
    copies: usize,
    /// What the unit is expected to take of the device.
    bytes: u64,
}

/// What it takes to load a unit again.
#[derive(Clone)]
struct Recipe {
    unit: Unit,
    dir: PathBuf,
    copies: usize,
}

/// The sessions of a unit's files, built but not yet in use (see [`Engine::build_unit`]).
pub struct Loaded {
    pools: Vec<(FileKey, SessionPool)>,
    /// What the unit is expected to take of the device (0 for the CPU).
    bytes: u64,
    dir: PathBuf,
    /// How many sessions of each file were asked for (fewer may have been built, when there was no room for more).
    copies: usize,
    /// Keeps other loads from counting on the room this one takes, until it is in use ([`Engine::install_unit`]).
    claim: Option<Claim>,
    /// Makes loads wait for this one to be in use (see [`Turns`]).
    turn: Option<Turn>,
    /// Every engine could be built in advance (the model has no input whose size is only known at run time), so this
    /// build is the whole price: a model that is not [`warmable`](Self::warmable) compiles on its first inference.
    pub warmable: bool,
}

impl Engine {
    pub fn new(cache_dir: PathBuf, cpu_only: bool) -> Result<Self> {
        Self::with_probe(cache_dir, cpu_only, Box::new(NvidiaSmi))
    }

    /// [`Engine::new`], asking `probe` how much memory the device has.
    pub fn with_probe(
        cache_dir: PathBuf,
        cpu_only: bool,
        probe: Box<dyn MemoryProbe>,
    ) -> Result<Self> {
        let env = ort::init().with_name("facefusion").build()?;
        std::fs::create_dir_all(&cache_dir)
            .with_context(|| format!("cannot create {}", cache_dir.display()))?;
        Ok(Self {
            env,
            cpu_only,
            sessions: RwLock::new(HashMap::new()),
            recipes: RwLock::new(HashMap::new()),
            clock: AtomicU64::new(0),
            paging: Mutex::new(()),
            room: Mutex::new(()),
            turns: Arc::default(),
            memory: Memory::new(probe),
            initializers: Cache::new(4),
            tensorrt: Tracker::new(&cache_dir.join("tensorrt")),
            coreml: Verdicts::new(&cache_dir),
            tuner: None,
            cache_dir,
            selected: RwLock::new(Selection {
                providers: default_providers(),
                device_id: 0,
            }),
        })
    }

    /// Tune how CoreML runs each model by running `program` (this program) for trials; `None` never tunes.
    #[must_use]
    pub fn with_tuner(mut self, program: Option<PathBuf>) -> Self {
        self.tuner = program;
        self
    }

    /// Choose the providers and device for sessions built from now on. Returns whether the choice changed, in which
    /// case already loaded models keep their old session until they are loaded again.
    pub fn set_providers(&self, requested: &[ExecutionProvider], device_id: u32) -> bool {
        let selected = Selection {
            providers: crate::providers::normalize(requested),
            device_id,
        };
        let mut current = self.selected.write();
        let changed = *current != selected;
        *current = selected;
        changed
    }

    pub fn providers_in_use(&self) -> Vec<ExecutionProvider> {
        self.selected.read().providers.clone()
    }

    /// Whether `unit` runs on the CPU whatever accelerator is selected: everything does when the server was started
    /// for the CPU, and some modules always do. (With CoreML, some model files do too, see [`Engine::coreml_setup`].)
    fn on_cpu(&self, unit: &Unit) -> bool {
        self.cpu_only || unit.id.module().cpu_only()
    }

    /// How CoreML runs the model file at `path` of `unit`: as the tuner found best, or else as it starts.
    fn coreml_setup(&self, unit: &Unit, path: &Path) -> Setup {
        self.coreml
            .get(path)
            .unwrap_or_else(|| coreml::default_setup(coreml::stem(path), unit.precision()))
    }

    /// Whether the file at `path` of `unit` runs on the CPU: the whole unit does, or CoreML leaves this file to it.
    fn file_on_cpu(&self, unit: &Unit, path: &Path) -> bool {
        self.on_cpu(unit) || (self.coreml_selected() && self.coreml_setup(unit, path) == Setup::Cpu)
    }

    fn coreml_selected(&self) -> bool {
        self.selected
            .read()
            .providers
            .contains(&ExecutionProvider::Coreml)
    }

    /// The providers the sessions of the file at `path` of `unit` are built with.
    fn providers(
        &self,
        unit: &Unit,
        path: &Path,
        level: Level,
    ) -> Vec<ep::ExecutionProviderDispatch> {
        if self.file_on_cpu(unit, path) {
            return vec![ep::CPU::default().build()];
        }
        let setup = self.coreml_setup(unit, path);
        let Selection {
            providers,
            device_id,
        } = &*self.selected.read();
        crate::providers::build(providers, *device_id, &self.cache_dir, setup, level)
    }

    /// Whether `unit` has a model file the CoreML tuner has not tried yet (as it is now, on this macOS).
    pub fn coreml_untuned(&self, unit: &Unit, dir: &Path) -> bool {
        self.tuner.is_some()
            && self.coreml_selected()
            && !self.on_cpu(unit)
            && unit.files.iter().any(|f| {
                let path = dir.join(&f.source_path);
                coreml::tunable(coreml::stem(&path))
                    && path.is_file()
                    && self.coreml.get(&path).is_none()
            })
    }

    /// Blocking, and minutes for a large model: try the CoreML setups of every model file of `unit` the tuner has not
    /// tried yet, in processes of their own, and keep the best (see [`coreml::choose`]). Returns whether any file now
    /// runs differently, so that the unit has to be loaded again to get it. A file that cannot be tried keeps the
    /// setup it starts with.
    pub fn tune_coreml(&self, unit: &Unit, dir: &Path) -> bool {
        let Some(program) = &self.tuner else {
            return false;
        };
        // an open image size is the crop, or for a frame enhancer its tile
        let size = unit
            .size()
            .ok()
            .or_else(|| unit.tile().ok().map(|[tile, ..]| Size::new(tile, tile)));
        let mut changed = false;
        for file in &unit.files {
            let path = dir.join(&file.source_path);
            let stem = coreml::stem(&path);
            if !coreml::tunable(stem) || self.coreml.get(&path).is_some() {
                continue;
            }
            let before = self.coreml_setup(unit, &path);
            let small =
                std::fs::metadata(&path).is_ok_and(|m| m.len() <= coreml::NEURAL_ENGINE_LIMIT);
            let setups: Vec<Setup> = Setup::ACCELERATED
                .into_iter()
                .filter(|s| small || !s.uses_neural_engine())
                .collect();
            let started = std::time::Instant::now();
            let trials = match coreml::run_trials(program, &path, size, &self.cache_dir, &setups) {
                Ok(trials) => trials,
                Err(e) => {
                    // it stays as it starts, and is not tried again until the file or macOS changes
                    tracing::warn!(
                        "{}: {stem} cannot be tried on CoreML ({e:#}); it stays {before}",
                        unit.id
                    );
                    self.coreml.put(&path, before, Vec::new());
                    continue;
                }
            };
            let chosen = coreml::choose(&trials).unwrap_or(before);
            let measured: Vec<String> = trials.iter().map(ToString::to_string).collect();
            tracing::info!(
                "{}: {stem} runs {chosen} on CoreML from now on, tried in {:.0} s: {}",
                unit.id,
                started.elapsed().as_secs_f64(),
                measured.join(", ")
            );
            self.coreml.put(&path, chosen, trials);
            changed |= chosen != before;
        }
        changed
    }

    fn device_id(&self) -> u32 {
        self.selected.read().device_id
    }

    /// Whether `unit` runs on TensorRT, which compiles every model before it can run it.
    pub fn tensorrt_in_use(&self, unit: &Unit) -> bool {
        !self.on_cpu(unit)
            && self
                .selected
                .read()
                .providers
                .contains(&ExecutionProvider::Tensorrt)
    }

    /// The level a load of `unit` starts with: the tuned engine if it exists, else the fast one. `None` when the
    /// model does not run on TensorRT.
    pub fn best_level(&self, unit: &Unit, dir: &Path) -> Option<Level> {
        self.tensorrt_in_use(unit).then(|| {
            if self.is_built(unit, dir, Level::Tuned) {
                Level::Tuned
            } else {
                Level::Fast
            }
        })
    }

    /// Whether a load of `unit` at `level` finds the TensorRT engine ready instead of compiling it.
    pub fn is_built(&self, unit: &Unit, dir: &Path, level: Level) -> bool {
        self.tensorrt.is_built(unit, dir, self.device_id(), level)
    }

    /// The models that were loaded on this machine before.
    pub fn used_units(&self) -> Vec<UnitId> {
        self.tensorrt.used()
    }

    /// Blocking: parse the model and build `copies` sessions (see [`SessionPool`]; at most [`MAX_COPIES`], at least
    /// one) of every file of the unit, and put them in use.
    pub fn load_unit(&self, unit: &Unit, dir: &Path, copies: usize) -> Result<()> {
        let level = self.best_level(unit, dir);
        let loaded = self.build_unit(unit, dir, copies, level)?;
        self.install_unit(unit, loaded);
        Ok(())
    }

    /// Blocking: build the sessions of every file of the unit without using them yet. With `level`, TensorRT compiles
    /// (or finds in its cache) the engines at that level, and a model whose input sizes are only known at run time is
    /// run once on zeros so that the engine exists before the first frame.
    ///
    /// When the models loaded already leave too little video memory, the ones used least recently give way first (see
    /// [`Engine::make_room`]); if the device still runs out, a model that is not running is dropped for each failure.
    pub fn build_unit(
        &self,
        unit: &Unit,
        dir: &Path,
        copies: usize,
        level: Option<Level>,
    ) -> Result<Loaded> {
        let copies = copies.clamp(1, MAX_COPIES);
        let (mut accelerated, mut warmable) = (true, true);
        if let Some(level) = level.filter(|&l| !self.is_built(unit, dir, l)) {
            tracing::info!(
                "{}: compiling the {level} TensorRT engine; this happens once and can take minutes",
                unit.id
            );
        }
        let file_bytes: u64 = unit
            .files
            .iter()
            .filter_map(|f| std::fs::metadata(dir.join(&f.source_path)).ok())
            .map(|m| m.len())
            .sum();
        let Room {
            claim,
            copies: built,
            bytes,
            turn,
        } = self.make_room(
            unit,
            file_bytes,
            copies,
            level.is_none_or(|l| self.is_built(unit, dir, l)),
        );
        let mut pools = Vec::with_capacity(unit.files.len());
        for file in &unit.files {
            let path = dir.join(&file.source_path);
            let mut sessions = Vec::with_capacity(built);
            let test_coreml = self.coreml_selected() && !self.file_on_cpu(unit, &path);
            // once the accelerator has failed this file, its other copies go straight to the CPU
            let mut file_on_cpu = false;
            for copy in 0..built {
                if file_on_cpu {
                    sessions.push(self.build_on_cpu(&path)?);
                    continue;
                }
                let mut session = match self.build_dropping(
                    unit,
                    &path,
                    level.unwrap_or(Level::Fast),
                ) {
                    Ok(session) => session,
                    // a second copy only makes things faster: do without it when there is no room
                    Err(e) if copy > 0 && is_out_of_memory(&format!("{e:#}")) => {
                        tracing::warn!(
                            "{}: no video memory for copy {} of {}, running with {copy}",
                            unit.id,
                            copy + 1,
                            path.display()
                        );
                        break;
                    }
                    Err(first) if is_out_of_memory(&format!("{first:#}")) => {
                        // the CPU would run it, but so slowly that this is an error, not a fallback
                        bail!(
                            "{}: not enough video memory, even with every other model dropped ({first:#}). \
                             Close other programs that use the GPU, or choose smaller models",
                            unit.id
                        );
                    }
                    Err(first) => {
                        // An accelerator that cannot compile a graph (CoreML does this for some ops) must not
                        // make the model unusable: retry on the CPU.
                        tracing::warn!(
                            "{}: accelerated load failed ({first}); retrying on CPU",
                            path.display()
                        );
                        (accelerated, file_on_cpu) = (false, true);
                        self.build_on_cpu(&path)
                            .with_context(|| format!("accelerated attempt: {first}"))?
                    }
                };
                if copy == 0
                    && !file_on_cpu
                    && test_coreml
                    && let Err(e) = test_run(&mut session, unit)
                {
                    tracing::warn!(
                        "{}: a test run on CoreML failed ({e:#}); running it on CPU",
                        path.display()
                    );
                    (accelerated, file_on_cpu) = (false, true);
                    session = self
                        .build_on_cpu(&path)
                        .with_context(|| format!("CoreML test run: {e:#}"))?;
                }
                if level.is_some() && accelerated {
                    warmable &= warm_up(&mut session, &unit.id);
                }
                sessions.push(session);
            }
            pools.push((file.key, SessionPool::new(sessions)));
        }
        if let Some(level) = level.filter(|_| accelerated) {
            self.tensorrt.remember(&unit.id);
            // an engine that only exists after the first frame is not worth swapping in for the fast one
            if level == Level::Fast || warmable {
                self.tensorrt.mark_built(unit, dir, self.device_id(), level);
            }
        }
        Ok(Loaded {
            pools,
            warmable,
            bytes: if accelerated { bytes } else { 0 },
            dir: dir.to_path_buf(),
            copies,
            claim,
            turn,
        })
    }

    /// Use the sessions of `loaded` for `unit` from now on. Callers that are already running keep the sessions they
    /// have until they are done with them.
    pub fn install_unit(&self, unit: &Unit, loaded: Loaded) {
        let Loaded {
            pools,
            bytes,
            dir,
            copies,
            claim,
            turn,
            ..
        } = loaded;
        let entry = InUse {
            files: pools
                .into_iter()
                .map(|(key, pool)| (key, Arc::new(pool)))
                .collect(),
            bytes,
            last_used: AtomicU64::new(self.tick()),
        };
        self.sessions.write().insert(unit.id.clone(), entry);
        self.recipes.write().insert(
            unit.id.clone(),
            Recipe {
                unit: unit.clone(),
                dir,
                copies,
            },
        );
        drop((claim, turn)); // from here on the model counts as loaded
    }

    /// Build one session, dropping a model that is not running whenever the device runs out of memory, for as long as
    /// there is one.
    fn build_dropping(&self, unit: &Unit, path: &Path, level: Level) -> Result<Session> {
        loop {
            match self.build(path, self.providers(unit, path, level)) {
                Err(e) if is_out_of_memory(&format!("{e:#}")) && self.drop_one(Some(&unit.id)) => {
                    tracing::warn!("{}: the device ran out of memory loading it", unit.id);
                }
                result => return result,
            }
        }
    }

    fn build_on_cpu(&self, path: &Path) -> Result<Session> {
        self.build(path, vec![ep::CPU::default().build()])
            .with_context(|| format!("loading {} on CPU", path.display()))
    }

    fn build(&self, path: &Path, providers: Vec<ep::ExecutionProviderDispatch>) -> Result<Session> {
        // ort defaults to auto device selection (always CoreML on macOS); pin it to CPU so that only the
        // providers listed here are ever used, which is what makes the CPU fallback a real fallback.
        // (a builder error carries the half-built builder, which cannot cross threads; `ort::Error` can)
        let plain = |e: ort::Error<SessionBuilder>| -> ort::Error { e.into() };
        let mut builder = Session::builder(&self.env)?
            .with_auto_device(AutoDevicePolicy::PreferCPU)
            .map_err(plain)?
            .with_execution_providers(providers)
            .map_err(plain)?;
        Ok(builder.commit_from_file(path)?)
    }

    /// The last initializer of an ONNX file (the inswapper's embedding matrix), read once: it is the same for every
    /// frame of every job.
    pub fn last_initializer(&self, path: &Path) -> Result<Arc<onnx_init::Tensor>> {
        self.initializers
            .get_or_try_insert_with(path.to_path_buf(), || {
                Ok(Arc::new(onnx_init::last_initializer(path)?))
            })
    }

    /// The loaded model `key` of `unit`. A model that gave way to another is loaded again first, so this can take as
    /// long as a load does.
    pub fn pool(&self, unit: &UnitId, key: FileKey) -> Result<SharedSession> {
        if let Some(pool) = self.resident(unit, key) {
            return Ok(pool);
        }
        self.page_in(unit)?;
        self.resident(unit, key)
            .ok_or_else(|| anyhow::anyhow!("model {unit}/{key} is not loaded"))
    }

    /// The pool of a model that is loaded now, counted as used.
    fn resident(&self, unit: &UnitId, key: FileKey) -> Option<SharedSession> {
        let sessions = self.sessions.read();
        let entry = sessions.get(unit)?;
        entry.last_used.store(self.tick(), Ordering::Relaxed);
        entry.files.get(&key).cloned()
    }

    fn tick(&self) -> u64 {
        self.clock.fetch_add(1, Ordering::Relaxed) + 1
    }

    /// Load a model that gave way again. Nothing happens for one that was never loaded or was freed on purpose
    /// ([`Engine::unload_unit`]).
    fn page_in(&self, id: &UnitId) -> Result<()> {
        let Some(recipe) = self.recipes.read().get(id).cloned() else {
            return Ok(());
        };
        let _one_at_a_time = self.paging.lock();
        if self.sessions.read().contains_key(id) {
            return Ok(()); // another thread was first
        }
        tracing::info!("{id}: loading it again, it gave way to another model");
        let level = self.best_level(&recipe.unit, &recipe.dir);
        let loaded = self.build_unit(&recipe.unit, &recipe.dir, recipe.copies, level)?;
        self.install_unit(&recipe.unit, loaded);
        Ok(())
    }

    /// Free `unit` on purpose: it stays gone until something loads it again.
    pub fn unload_unit(&self, unit: &Unit) {
        self.sessions.write().remove(&unit.id);
        self.recipes.write().remove(&unit.id);
    }

    /// Whether any of `ids` was loaded and has given way to another model since. Running them takes a load each time
    /// they come round, so a run over many frames is better done a stage at a time then.
    pub fn is_paged_out(&self, ids: &[UnitId]) -> bool {
        let sessions = self.sessions.read();
        let recipes = self.recipes.read();
        ids.iter()
            .any(|id| recipes.contains_key(id) && !sessions.contains_key(id))
    }

    /// Cap what models take of the video memory at `mib` MiB; 0 leaves it to what the device has free.
    pub fn set_memory_limit(&self, mib: u64) {
        self.memory.set_limit_mib(mib);
    }

    /// Whether `unit` runs on an accelerator, so that it takes device memory.
    fn on_device(&self, unit: &Unit) -> bool {
        !self.on_cpu(unit)
            && self
                .selected
                .read()
                .providers
                .iter()
                .any(|p| *p != ExecutionProvider::Cpu)
    }

    /// The GPU to ask about free memory; only NVIDIA cards can be asked.
    fn probed_device(&self) -> Option<u32> {
        let selected = self.selected.read();
        (!self.cpu_only
            && selected
                .providers
                .iter()
                .any(|p| matches!(p, ExecutionProvider::Cuda | ExecutionProvider::Tensorrt)))
        .then_some(selected.device_id)
    }

    /// Everything that is loaded and takes device memory.
    fn residents(&self) -> Vec<Resident> {
        self.sessions
            .read()
            .iter()
            .map(|(id, entry)| Resident {
                id: id.clone(),
                bytes: entry.bytes,
                last_used: entry.last_used.load(Ordering::Relaxed),
                idle: entry.is_idle(),
            })
            .collect()
    }

    /// Before `unit` (of `file_bytes` in all, with `copies` sessions of each file) is loaded, drop the models that have
    /// been idle longest until it fits in the video memory; if it does not fit even then, with one session of each
    /// file. Does nothing while the models fit, and when there is no limit (a CPU run, or a card that cannot be asked
    /// and no cap set).
    ///
    /// Where there may be a limit, loads take turns, so that each sees what the one before it left: the turn lasts until
    /// the model is installed. (Not for a TensorRT compile, `queue` false: it takes minutes and must not stall the
    /// loads of models that are in use.) The claim in the result is what stands for the model until then.
    fn make_room(&self, unit: &Unit, file_bytes: u64, copies: usize, queue: bool) -> Room {
        let mut room = Room {
            turn: None,
            claim: None,
            copies,
            bytes: 0,
        };
        if !self.on_device(unit) {
            return room;
        }
        let device = self.probed_device();
        if queue && self.memory.may_limit(device) {
            room.turn = Some(self.turns.take());
        }
        let _deciding = self.room.lock();
        let others: Vec<Resident> = self
            .residents()
            .into_iter()
            .filter(|r| r.id != unit.id)
            .collect();
        let held = others.iter().map(|r| r.bytes).sum();
        let mut bytes = residency::estimate(file_bytes, copies);
        if let Some(limit) = self.memory.limit(device, held) {
            let claimed = self.memory.claimed();
            if copies > 1 && !residency::fits(&others, claimed, bytes, limit) {
                room.copies = 1;
                bytes = residency::estimate(file_bytes, 1);
            }
            for id in residency::victims(&others, claimed, bytes, limit) {
                if self.drop_if_idle(&id) {
                    tracing::info!(
                        "{id}: dropped to make room for {} ({} MiB wanted, {} MiB allowed)",
                        unit.id,
                        bytes / residency::MIB,
                        limit / residency::MIB
                    );
                }
            }
        }
        room.bytes = bytes;
        room.claim = Some(self.memory.claim(bytes));
        room
    }

    /// Drop `id` if nothing is running on it. Its recipe stays, so it loads again when it is asked for.
    fn drop_if_idle(&self, id: &UnitId) -> bool {
        let mut sessions = self.sessions.write();
        if sessions.get(id).is_some_and(InUse::is_idle) {
            sessions.remove(id);
            return true;
        }
        false
    }

    /// The device ran out of memory: drop the model that was used longest ago and is not running (other than `keep`,
    /// the one that needs the room). Whether there was one.
    fn drop_one(&self, keep: Option<&UnitId>) -> bool {
        let oldest = self
            .residents()
            .into_iter()
            .filter(|r| r.idle && r.bytes > 0 && Some(&r.id) != keep)
            .min_by_key(|r| r.last_used);
        let Some(oldest) = oldest else {
            return false;
        };
        let dropped = self.drop_if_idle(&oldest.id);
        if dropped {
            tracing::warn!("{}: dropped, the device ran out of memory", oldest.id);
        }
        dropped
    }

    /// A run of `unit` failed for want of memory: make room by dropping another model. Whether that could be done,
    /// that is whether it is worth running again.
    pub fn free_memory_for(&self, unit: &UnitId) -> bool {
        self.drop_one(Some(unit))
    }
}

/// An input of zeros for every input of `session`, and whether any of its sizes is only known at run time. The batch (a
/// leading dynamic dimension) is 1, which is what the processors send; with `image`, an open height and width of an
/// image input (`[batch, channels, height, width]`) are that size. `None` for a model with another dynamic dimension
/// or an input that is not a float tensor: what to feed it is only known when it is used.
fn zero_feeds(
    session: &Session,
    image: Option<Size>,
) -> Option<(Vec<(String, SessionInputValue<'static>)>, bool)> {
    let mut feeds = Vec::new();
    let mut dynamic = false;
    for input in session.inputs() {
        let mut shape = input.dtype().tensor_shape()?.to_vec();
        dynamic |= shape.iter().any(|&d| d < 0);
        if let Some(batch) = shape.first_mut().filter(|d| **d < 0) {
            *batch = 1;
        }
        if let (Some(size), [_, _, h, w]) = (image, shape.as_mut_slice()) {
            for (d, known) in [(h, size.h), (w, size.w)] {
                if *d < 0 {
                    *d = i64::try_from(known).ok()?;
                }
            }
        }
        if shape.iter().any(|&d| d < 0) {
            return None;
        }
        let len = shape.iter().map(|&d| d as usize).product();
        let value: SessionInputValue<'static> = match input.dtype().tensor_type()? {
            TensorElementType::Float32 => Tensor::from_array((shape, vec![0f32; len])).ok()?.into(),
            TensorElementType::Float64 => Tensor::from_array((shape, vec![0f64; len])).ok()?.into(),
            _ => return None,
        };
        feeds.push((input.name().to_string(), value));
    }
    Some((feeds, dynamic))
}

/// Run `session` once on zeros when an input's size is not fixed, because TensorRT compiles such a model on its first
/// inference, not when the session is created. Returns whether the engine is now built: `false` when there is nothing
/// to feed it yet (see [`zero_feeds`]), whose engine is only built when it is used.
fn warm_up(session: &mut Session, unit: &UnitId) -> bool {
    let Some((feeds, dynamic)) = zero_feeds(session, None) else {
        return false;
    };
    if !dynamic {
        return true;
    }
    match session.run(feeds) {
        Ok(_) => true,
        Err(e) => {
            tracing::warn!("{unit}: the warm-up run failed ({e}); the model compiles on first use");
            false
        }
    }
}

/// CoreML can build a session for a graph that it then cannot run (rmbg_2.0 on the GPU: the session loads, its first
/// inference fails). Run `session` once on zeros, an image input at the model's own size, to find out before anything
/// depends on it. A model with nothing to feed it yet (see [`zero_feeds`]) passes untested.
fn test_run(session: &mut Session, unit: &Unit) -> Result<()> {
    let Some((feeds, _)) = zero_feeds(session, unit.size().ok()) else {
        return Ok(());
    };
    session.run(feeds)?;
    Ok(())
}

/// ONNX Runtime allows one environment per process, so tests share one engine.
#[cfg(test)]
pub fn test_engine() -> Arc<Engine> {
    static ENGINE: std::sync::OnceLock<Arc<Engine>> = std::sync::OnceLock::new();
    ENGINE
        .get_or_init(|| {
            Arc::new(Engine::new(std::env::temp_dir().join("ff-test-cache"), false).unwrap())
        })
        .clone()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn set_providers_reports_changes() {
        // ONNX Runtime allows one environment per process, so use the shared engine and put the selection back
        let engine = test_engine();
        let original = (engine.providers_in_use(), engine.selected.read().device_id);
        engine.set_providers(&default_providers(), 0);
        assert!(
            !engine.set_providers(&default_providers(), 0),
            "the default is already selected"
        );
        assert!(
            engine.set_providers(&default_providers(), 1),
            "a different device is a change"
        );
        assert!(
            engine.set_providers(&[ExecutionProvider::Cpu], 0)
                || default_providers() == [ExecutionProvider::Cpu]
        );
        assert_eq!(engine.providers_in_use(), [ExecutionProvider::Cpu]);
        assert!(!engine.set_providers(&[ExecutionProvider::Cpu], 0));
        engine.set_providers(&original.0, original.1);
    }
}
