//! Tracks how ready the server side is, per model unit, and lets jobs wait for it.
//!
//! The UI never blocks on this: it renders from the snapshot stream, and a job simply
//! sits in the queue as `waiting` until every unit it needs is `ready`.

use crate::{
    download,
    engine::{Engine, MAX_COPIES},
    error::{ModelFailed, ShuttingDown},
    options::VideoMemoryStrategy,
    registry::Registry,
    tensorrt::{self, Job, Level},
    unit_id::UnitId,
};
use parking_lot::Mutex;
use serde::Serialize;
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::{Duration, Instant},
};
use tokio::sync::{Notify, watch};

/// Where a model is on its way to being usable, and what is known at that point: only a download has byte counts and
/// only a failure has an error. On the wire `phase` names the phase and the fields it carries sit next to it.
#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(tag = "phase", rename_all = "lowercase")]
pub enum Phase {
    Idle,
    Downloading {
        downloaded: u64,
        /// 0 until the first file's size is known.
        total: u64,
    },
    Loading,
    /// TensorRT is compiling the model for this GPU: the first time only, and it can take minutes. (Also while the
    /// compile waits for another one to finish, they run one at a time.)
    Compiling,
    Ready,
    /// Freed after a job (`video_memory_strategy`); loaded again the next time something needs it.
    Released,
    Failed {
        error: String,
    },
}

impl Phase {
    /// 0..=1 for one unit: downloading is 0..0.9, loading 0.9..1. A freed model counts as done, it loads again when
    /// something needs it.
    fn progress(&self) -> f32 {
        match self {
            Self::Idle | Self::Failed { .. } | Self::Downloading { total: 0, .. } => 0.0,
            Self::Downloading { downloaded, total } => 0.9 * *downloaded as f32 / *total as f32,
            Self::Loading | Self::Compiling => 0.92,
            Self::Ready | Self::Released => 1.0,
        }
    }

    /// Nothing is under way, so a request for the unit has to start it.
    fn is_startable(&self) -> bool {
        matches!(self, Self::Idle | Self::Failed { .. } | Self::Released)
    }

    /// Loaded, or freed to be loaded again: not a reason for anything to wait.
    fn is_usable(&self) -> bool {
        matches!(self, Self::Ready | Self::Released)
    }
}

#[derive(Clone, Debug)]
pub struct UnitStatus {
    pub id: UnitId,
    pub label: String,
    pub phase: Phase,
    /// Ready, and a faster TensorRT engine is being compiled, or CoreML setups are being tried, in the background; what
    /// comes out of it replaces the sessions in use when done.
    pub tuning: bool,
}

impl Serialize for UnitStatus {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        #[derive(Serialize)]
        struct Wire<'a> {
            id: &'a UnitId,
            label: &'a str,
            #[serde(flatten)]
            phase: &'a Phase,
            progress: f32,
            tuning: bool,
        }
        Wire {
            id: &self.id,
            label: &self.label,
            phase: &self.phase,
            progress: self.phase.progress(),
            tuning: self.tuning,
        }
        .serialize(serializer)
    }
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct Snapshot {
    /// Units the current settings need.
    pub required: Vec<UnitStatus>,
    /// Mean progress over `required` (1.0 when nothing is required).
    pub progress: f32,
    pub ready: bool,
    pub failed: bool,
}

struct State {
    units: BTreeMap<UnitId, UnitStatus>,
    required: BTreeSet<UnitId>,
    /// How many sessions of each model to build: one per worker thread the settings asked for, up to what pays off.
    /// Models that are already loaded keep the pool they have.
    copies: usize,
    /// Bumped when the execution providers change, so a load that started before it is redone.
    generation: u64,
    /// The TensorRT builds the background worker has tried this run, with or without success: they are not retried.
    /// (A model that cannot be built ahead of time is in here too.)
    settled: BTreeSet<(UnitId, Level)>,
    /// The models the CoreML tuner has had this run (see [`Engine::tune_coreml`]); it does not try one twice.
    coreml_settled: BTreeSet<UnitId>,
}

impl Default for State {
    fn default() -> Self {
        Self {
            units: BTreeMap::new(),
            required: BTreeSet::new(),
            copies: MAX_COPIES,
            generation: 0,
            settled: BTreeSet::new(),
            coreml_settled: BTreeSet::new(),
        }
    }
}

pub struct Readiness {
    registry: Arc<Registry>,
    engine: Arc<Engine>,
    client: reqwest::Client,
    state: Mutex<State>,
    tx: watch::Sender<Snapshot>,
    /// Held while TensorRT compiles an engine, so that builds run one at a time: they use a lot of GPU memory and
    /// would slow every model that is running. It is fair: a model that is waiting to load is served before the
    /// background worker takes its next job.
    build_lock: tokio::sync::Mutex<()>,
    tune_wake: Notify,
    tuner_started: AtomicBool,
}

impl Readiness {
    pub fn new(registry: Arc<Registry>, engine: Arc<Engine>) -> anyhow::Result<Arc<Self>> {
        let (tx, _) = watch::channel(Snapshot {
            progress: 1.0,
            ready: true,
            ..Default::default()
        });
        Ok(Arc::new(Self {
            registry,
            engine,
            client: reqwest::Client::builder()
                .user_agent("facefusion")
                .connect_timeout(Duration::from_secs(10))
                .build()?,
            state: Mutex::new(State::default()),
            tx,
            build_lock: tokio::sync::Mutex::new(()),
            tune_wake: Notify::new(),
            tuner_started: AtomicBool::new(false),
        }))
    }

    /// The HTTP client downloads use.
    pub fn client(&self) -> &reqwest::Client {
        &self.client
    }

    pub fn subscribe(&self) -> watch::Receiver<Snapshot> {
        self.tx.subscribe()
    }

    /// Replace the set of units the current settings need and start preparing any that are idle; models loaded from
    /// now on get a session for each of `threads` worker threads. Returns immediately; all work happens on
    /// background tasks.
    pub fn require(self: &Arc<Self>, ids: Vec<UnitId>, threads: usize) {
        let ids: Vec<UnitId> = ids
            .into_iter()
            .filter(|id| self.registry.unit(id).is_some())
            .collect();
        {
            let mut state = self.state.lock();
            state.required = ids.iter().cloned().collect();
            state.copies = threads.clamp(1, MAX_COPIES);
        }
        self.ensure(ids);
        self.poke_tuner();
    }

    /// Start preparing units without changing which ones the UI is showing (used by queued jobs).
    pub fn ensure(self: &Arc<Self>, ids: Vec<UnitId>) {
        let mut to_start = Vec::new();
        {
            let mut state = self.state.lock();
            for id in ids {
                let Some(unit) = self.registry.unit(&id) else {
                    continue;
                };
                let status = state.units.entry(id.clone()).or_insert_with(|| UnitStatus {
                    id: id.clone(),
                    label: unit.label.clone(),
                    phase: Phase::Idle,
                    tuning: false,
                });
                // Failed units are retried whenever something asks for them again.
                if status.phase.is_startable() {
                    status.phase = Phase::Downloading {
                        downloaded: 0,
                        total: 0,
                    };
                    to_start.push(id);
                }
            }
        }
        self.publish();
        for id in to_start {
            self.spawn_prepare(id);
        }
    }

    /// Prepare `id` in the background. If that task dies (a panic), the unit is marked failed: it would otherwise sit at
    /// "downloading" for ever and everything waiting for it with it.
    fn spawn_prepare(self: &Arc<Self>, id: UnitId) {
        let this = self.clone();
        tokio::spawn(async move {
            let task = tokio::spawn({
                let (this, id) = (this.clone(), id.clone());
                async move { this.prepare(id).await }
            });
            if let Err(e) = task.await {
                this.fail(
                    &id,
                    format!("preparing the model stopped unexpectedly: {e}"),
                );
            }
        });
    }

    async fn prepare(self: Arc<Self>, id: UnitId) {
        let Some(unit) = self.registry.unit(&id).cloned() else {
            return;
        };
        let dir = self.registry.models_dir.clone();

        // Download every file, summing progress across them.
        let mut finished = 0u64;
        let mut last_emit: Option<Instant> = None;
        for file in &unit.files {
            let base = finished;
            let result =
                download::ensure_file(&self.client, &self.registry, file, &dir, |done, total| {
                    if last_emit.is_none_or(|at| at.elapsed() > Duration::from_millis(100)) {
                        last_emit = Some(Instant::now());
                        self.update(&id, |s| {
                            if let Phase::Downloading {
                                downloaded,
                                total: known,
                            } = &mut s.phase
                            {
                                *downloaded = base + done;
                                *known = (*known).max(base + total);
                            }
                        });
                    }
                })
                .await;
            if let Err(e) = result {
                return self.fail(&id, format!("{e:#}"));
            }
            finished = tokio::fs::metadata(dir.join(&file.source_path))
                .await
                .map_or(finished, |m| m.len());
        }
        // TensorRT compiles a model the first time it sees it. Say so, and wait for any other compile to be done:
        // they run one at a time.
        let level = self.engine.best_level(&unit, &dir);
        let build = match level {
            Some(level) if !self.engine.is_built(&unit, &dir, level) => {
                self.update(&id, |s| s.phase = Phase::Compiling);
                Some(self.build_lock.lock().await)
            }
            _ => {
                self.update(&id, |s| s.phase = Phase::Loading);
                None
            }
        };

        let engine = self.engine.clone();
        let (generation, copies) = {
            let state = self.state.lock();
            (state.generation, state.copies)
        };
        let built = tokio::task::spawn_blocking({
            let unit = unit.clone();
            move || engine.build_unit(&unit, &dir, copies, level)
        })
        .await;
        drop(build);
        match built {
            Ok(Ok(loaded)) => {
                let current = {
                    let mut state = self.state.lock();
                    let current = state.generation == generation;
                    if current {
                        if level.is_some() && !loaded.warmable {
                            // nothing to compile ahead of time, see `tune`
                            state.settled.insert((id.clone(), Level::Tuned));
                        }
                        self.engine.install_unit(&unit, loaded);
                    }
                    current
                };
                if current {
                    self.update(&id, |s| s.phase = Phase::Ready);
                    self.poke_tuner();
                } else {
                    // the providers changed while this model was loading: load it again with the new ones
                    self.update(&id, |s| s.phase = Phase::Idle);
                    self.ensure(vec![id]);
                }
            }
            Ok(Err(e)) => self.fail(&id, format!("{e:#}")),
            Err(e) => self.fail(&id, e.to_string()),
        }
    }

    fn poke_tuner(self: &Arc<Self>) {
        if !self.tuner_started.swap(true, Ordering::AcqRel) {
            if tokio::runtime::Handle::try_current().is_err() {
                self.tuner_started.store(false, Ordering::Release);
                return;
            }
            tokio::spawn(self.clone().tune_loop());
        }
        self.tune_wake.notify_one();
    }

    /// Builds the TensorRT engines nobody is waiting for, one at a time, whenever no load needs the GPU (see
    /// [`tensorrt::pick_job`] for the order); with CoreML, tries the setups of the models that are loaded.
    async fn tune_loop(self: Arc<Self>) {
        loop {
            let worked = {
                let _build = self.build_lock.lock().await;
                if let Some(job) = self.next_job() {
                    self.tune(job).await;
                    true
                } else if let Some(id) = self.next_coreml_job() {
                    self.tune_coreml(id).await;
                    true
                } else {
                    false
                }
            };
            if !worked {
                self.tune_wake.notified().await;
            }
        }
    }

    fn next_job(&self) -> Option<Job> {
        let dir = &self.registry.models_dir;
        let usable = |id: &UnitId| {
            self.registry
                .unit(id)
                .is_some_and(|unit| self.engine.tensorrt_in_use(unit))
        };
        let (loaded, idle, settled) = {
            let state = self.state.lock();
            let mut loaded: Vec<&UnitStatus> = state
                .units
                .values()
                .filter(|s| s.phase == Phase::Ready && usable(&s.id))
                .collect();
            // what the settings need now before what some job happened to load
            loaded.sort_by_key(|s| !state.required.contains(&s.id));
            let loaded: Vec<UnitId> = loaded.into_iter().map(|s| s.id.clone()).collect();
            let idle: Vec<UnitId> = self
                .engine
                .used_units()
                .into_iter()
                .filter(|id| {
                    state.units.get(id).is_none_or(|s| {
                        matches!(
                            s.phase,
                            Phase::Idle | Phase::Released | Phase::Failed { .. }
                        )
                    })
                })
                .filter(|id| usable(id))
                // never downloads: only what is on disk
                .filter(|id| {
                    self.registry
                        .unit(id)
                        .is_some_and(|u| u.files.iter().all(|f| dir.join(&f.source_path).is_file()))
                })
                .collect();
            (loaded, idle, state.settled.clone())
        };
        tensorrt::pick_job(
            &loaded,
            &idle,
            |id, level| {
                // an unknown model has nothing to build
                self.registry
                    .unit(id)
                    .is_none_or(|unit| self.engine.is_built(unit, dir, level))
            },
            |id, level| settled.contains(&(id.clone(), level)),
        )
    }

    /// A loaded model with a file the CoreML tuner has not tried, what the settings need first.
    fn next_coreml_job(&self) -> Option<UnitId> {
        let dir = &self.registry.models_dir;
        let state = self.state.lock();
        let mut candidates: Vec<&UnitId> = state
            .units
            .values()
            .filter(|s| s.phase == Phase::Ready && !state.coreml_settled.contains(&s.id))
            .map(|s| &s.id)
            .collect();
        candidates.sort_by_key(|id| !state.required.contains(*id));
        candidates
            .into_iter()
            .find(|id| {
                self.registry
                    .unit(id)
                    .is_some_and(|unit| self.engine.coreml_untuned(unit, dir))
            })
            .cloned()
    }

    /// Try the CoreML setups of `id`'s model files; when one now runs differently, load the model again and put the new
    /// sessions in use, unless it was freed or the providers changed meanwhile.
    async fn tune_coreml(self: &Arc<Self>, id: UnitId) {
        let Some(unit) = self.registry.unit(&id).cloned() else {
            return;
        };
        let (generation, copies) = {
            let mut state = self.state.lock();
            state.coreml_settled.insert(id.clone());
            (state.generation, state.copies)
        };
        self.update(&id, |s| s.tuning = true);
        let engine = self.engine.clone();
        let dir = self.registry.models_dir.clone();
        let rebuilt = tokio::task::spawn_blocking({
            let unit = unit.clone();
            move || {
                if !engine.tune_coreml(&unit, &dir) {
                    return Ok(None);
                }
                engine.build_unit(&unit, &dir, copies, None).map(Some)
            }
        })
        .await;
        match rebuilt {
            Ok(Ok(Some(loaded))) => {
                let state = self.state.lock();
                let unchanged = state.generation == generation
                    && state
                        .units
                        .get(&id)
                        .is_some_and(|s| s.phase == Phase::Ready);
                if unchanged {
                    self.engine.install_unit(&unit, loaded);
                    tracing::info!("{id}: now running on the CoreML setups the tuner chose");
                }
            }
            Ok(Ok(None)) => {}
            Ok(Err(e)) => {
                tracing::warn!("{id}: loading it with the tuned CoreML setups failed: {e:#}");
            }
            Err(e) => tracing::warn!("{id}: tuning it for CoreML stopped: {e}"),
        }
        self.update(&id, |s| s.tuning = false);
    }

    /// Build one engine. For a model in use the result replaces its sessions, unless it was freed or its providers
    /// changed meanwhile; otherwise the engine only has to end up in the cache.
    async fn tune(self: &Arc<Self>, job: Job) {
        let Job {
            unit: id,
            level,
            swap_in,
        } = job;
        let Some(unit) = self.registry.unit(&id).cloned() else {
            return;
        };
        let (generation, copies) = {
            let mut state = self.state.lock();
            state.settled.insert((id.clone(), level));
            (state.generation, if swap_in { state.copies } else { 1 })
        };
        if swap_in {
            self.update(&id, |s| s.tuning = true);
        }
        let engine = self.engine.clone();
        let dir = self.registry.models_dir.clone();
        let built = tokio::task::spawn_blocking({
            let unit = unit.clone();
            move || engine.build_unit(&unit, &dir, copies, Some(level))
        })
        .await;
        match built {
            Ok(Ok(loaded)) if !loaded.warmable && level == Level::Tuned => {
                tracing::info!(
                    "{id}: its input sizes are only known at run time, so it is not tuned ahead of time"
                );
            }
            Ok(Ok(loaded)) if swap_in => {
                let state = self.state.lock();
                let unchanged = state.generation == generation
                    && state
                        .units
                        .get(&id)
                        .is_some_and(|s| s.phase == Phase::Ready);
                if unchanged {
                    self.engine.install_unit(&unit, loaded);
                    tracing::info!("{id}: now running on the {level} TensorRT engine");
                }
            }
            Ok(Ok(_)) => tracing::info!("{id}: the {level} TensorRT engine is built"),
            Ok(Err(e)) => {
                tracing::warn!("{id}: building the {level} TensorRT engine failed: {e:#}");
            }
            Err(e) => tracing::warn!("{id}: building the {level} TensorRT engine stopped: {e}"),
        }
        if swap_in {
            self.update(&id, |s| s.tuning = false);
        }
    }

    fn fail(&self, id: &UnitId, error: String) {
        tracing::error!("{id}: {error}");
        self.update(id, |s| s.phase = Phase::Failed { error });
    }

    fn update(&self, id: &UnitId, f: impl FnOnce(&mut UnitStatus)) {
        if let Some(status) = self.state.lock().units.get_mut(id) {
            f(status);
        }
        self.publish();
    }

    fn publish(&self) {
        let required: Vec<UnitStatus> = {
            let state = self.state.lock();
            state
                .required
                .iter()
                .filter_map(|id| state.units.get(id).cloned())
                .collect()
        };
        let progress = if required.is_empty() {
            1.0
        } else {
            required.iter().map(|u| u.phase.progress()).sum::<f32>() / required.len() as f32
        };
        let snapshot = Snapshot {
            ready: required.iter().all(|u| u.phase.is_usable()),
            failed: required
                .iter()
                .any(|u| matches!(u.phase, Phase::Failed { .. })),
            progress,
            required,
        };
        self.tx.send_replace(snapshot);
    }

    /// The execution providers changed: every loaded model has to be built again with the new ones. Sessions that are
    /// in use keep working until their replacement is loaded, so a running job is not disturbed.
    pub fn reload_all(self: &Arc<Self>) {
        {
            let mut state = self.state.lock();
            state.generation += 1;
            state.settled.clear();
            state.coreml_settled.clear();
            for status in state.units.values_mut() {
                if status.phase.is_usable() {
                    status.phase = Phase::Idle;
                }
            }
        }
        let required: Vec<UnitId> = self.state.lock().required.iter().cloned().collect();
        self.ensure(required);
        self.publish();
    }

    /// `video_memory_strategy` after a job: `moderate` frees the processors' models, `strict` also the face analysers,
    /// the content analyser and the voice extractor. `tolerant` keeps everything loaded.
    pub fn release(&self, strategy: VideoMemoryStrategy, units: &[UnitId]) {
        if strategy == VideoMemoryStrategy::Tolerant {
            return;
        }
        let mut freed = Vec::new();
        {
            let mut state = self.state.lock();
            for id in units {
                if id.module().is_analyser() && strategy != VideoMemoryStrategy::Strict {
                    continue;
                }
                if let Some(status) = state.units.get_mut(id).filter(|s| s.phase == Phase::Ready) {
                    status.phase = Phase::Released;
                    freed.push(id.clone());
                }
            }
        }
        for id in &freed {
            if let Some(unit) = self.registry.unit(id) {
                self.engine.unload_unit(unit);
            }
        }
        if !freed.is_empty() {
            tracing::info!(
                "video memory strategy {strategy}: freed {} model(s)",
                freed.len()
            );
            self.publish();
        }
    }

    /// Resolves once every unit in `ids` is ready; errors if one of them fails.
    pub async fn wait_ready(&self, ids: &[UnitId]) -> Result<(), anyhow::Error> {
        self.registry.check_known(ids)?;
        let mut rx = self.tx.subscribe();
        loop {
            {
                let state = self.state.lock();
                let mut all = true;
                for id in ids {
                    match state.units.get(id).map(|u| &u.phase) {
                        Some(Phase::Ready) => {}
                        Some(Phase::Failed { error }) => {
                            return Err(ModelFailed {
                                unit: id.clone(),
                                message: error.clone(),
                            }
                            .into());
                        }
                        _ => all = false,
                    }
                }
                if all {
                    return Ok(());
                }
            }
            if rx.changed().await.is_err() {
                return Err(ShuttingDown.into());
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn id(text: &str) -> UnitId {
        text.parse().unwrap()
    }

    fn ids(texts: &[&str]) -> Vec<UnitId> {
        texts.iter().map(|t| id(t)).collect()
    }

    fn readiness_with(units: &[&str]) -> Arc<Readiness> {
        let registry = Arc::new(Registry::load(std::path::PathBuf::from("unused")).unwrap());
        let readiness = Readiness::new(registry, crate::engine::test_engine()).unwrap();
        {
            let mut state = readiness.state.lock();
            for unit in ids(units) {
                state.units.insert(
                    unit.clone(),
                    UnitStatus {
                        id: unit.clone(),
                        label: unit.to_string(),
                        phase: Phase::Ready,
                        tuning: false,
                    },
                );
                state.required.insert(unit);
            }
        }
        readiness.publish();
        readiness
    }

    fn phases(r: &Readiness) -> Vec<(String, Phase)> {
        r.state
            .lock()
            .units
            .values()
            .map(|u| (u.id.to_string(), u.phase.clone()))
            .collect()
    }

    const UNITS: [&str; 3] = [
        "face_swapper:hyperswap_1a_256",
        "face_detector:yolo_face",
        "content_analyser:nsfw_1",
    ];

    #[test]
    fn video_memory_strategy_decides_what_is_freed() {
        let all = ids(&UNITS);
        for (strategy, freed) in [
            (VideoMemoryStrategy::Tolerant, vec![]),
            (
                VideoMemoryStrategy::Moderate,
                vec!["face_swapper:hyperswap_1a_256"],
            ),
            (VideoMemoryStrategy::Strict, UNITS.to_vec()),
        ] {
            let r = readiness_with(&UNITS);
            r.release(strategy, &all);
            let got: Vec<String> = phases(&r)
                .into_iter()
                .filter(|(_, p)| *p == Phase::Released)
                .map(|(id, _)| id)
                .collect();
            let mut want: Vec<String> =
                freed.iter().map(std::string::ToString::to_string).collect();
            want.sort();
            assert_eq!(got, want, "{strategy}");
        }
    }

    #[test]
    fn freed_models_do_not_make_the_server_look_unready() {
        let r = readiness_with(&UNITS);
        r.release(VideoMemoryStrategy::Strict, &ids(&UNITS));
        let snapshot = r.subscribe().borrow().clone();
        assert!(snapshot.ready && !snapshot.failed && snapshot.progress == 1.0);
    }

    #[test]
    fn only_units_the_job_used_are_freed() {
        let r = readiness_with(&UNITS);
        r.release(
            VideoMemoryStrategy::Strict,
            &ids(&["face_swapper:hyperswap_1a_256"]),
        );
        let freed = phases(&r)
            .into_iter()
            .filter(|(_, p)| *p == Phase::Released)
            .count();
        assert_eq!(freed, 1);
    }

    #[tokio::test]
    async fn waiting_for_a_model_that_does_not_exist_fails_at_once() {
        let r = readiness_with(&UNITS);
        let error = r
            .wait_ready(&ids(&["face_enhancer:nope"]))
            .await
            .unwrap_err();
        assert_eq!(error.to_string(), "unknown model `face_enhancer:nope`");
        assert!(
            r.wait_ready(&ids(&UNITS)).await.is_ok(),
            "ready models still resolve"
        );
    }

    #[tokio::test]
    async fn changing_providers_marks_loaded_models_for_reloading() {
        // nothing is required, so nothing starts loading: the models are just no longer considered ready
        let r = readiness_with(&UNITS);
        r.state.lock().required.clear();
        r.release(
            VideoMemoryStrategy::Strict,
            &ids(&["face_detector:yolo_face"]),
        );
        r.reload_all();
        assert!(
            phases(&r).iter().all(|(_, p)| *p == Phase::Idle),
            "{:?}",
            phases(&r)
        );
    }
}
