//! ONNX Runtime session cache. Loading happens on blocking threads and never touches the UI path.

use crate::{
    cache::Cache,
    onnx_init,
    options::{ExecutionProvider, FileKey},
    registry::Unit,
    unit_id::UnitId,
};
use anyhow::{Context, Result};
use crossbeam_channel::{Receiver, Sender, unbounded};
use ort::{
    environment::Environment,
    ep,
    session::{
        Session,
        builder::{AutoDevicePolicy, SessionBuilder},
    },
};
use parking_lot::RwLock;
use safe_manually_drop::{DropManually, SafeManuallyDrop};
use std::{
    collections::HashMap,
    ops::{Deref, DerefMut},
    path::{Path, PathBuf},
    sync::Arc,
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
    /// By unit, then by the key of the file in it. Nested, so that a lookup (per frame, per model) allocates nothing.
    sessions: RwLock<HashMap<UnitId, HashMap<FileKey, SharedSession>>>,
    /// Weights read straight out of model files (see [`Engine::last_initializer`]).
    initializers: Cache<PathBuf, Arc<onnx_init::Tensor>>,
    selected: RwLock<Selection>,
}

impl Engine {
    pub fn new(cache_dir: PathBuf, cpu_only: bool) -> Result<Self> {
        let env = ort::init().with_name("facefusion").build()?;
        std::fs::create_dir_all(&cache_dir)
            .with_context(|| format!("cannot create {}", cache_dir.display()))?;
        Ok(Self {
            env,
            cache_dir,
            cpu_only,
            sessions: RwLock::new(HashMap::new()),
            initializers: Cache::new(4),
            selected: RwLock::new(Selection {
                providers: default_providers(),
                device_id: 0,
            }),
        })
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

    /// The providers `unit`'s sessions are built with. Half precision models are told apart because CoreML runs those
    /// as ML Programs on CPU+GPU.
    fn providers(&self, unit: &Unit) -> Vec<ep::ExecutionProviderDispatch> {
        if unit.id.module().cpu_only() || self.cpu_only {
            return vec![ep::CPU::default().build()];
        }
        let Selection {
            providers,
            device_id,
        } = &*self.selected.read();
        crate::providers::build(providers, *device_id, &self.cache_dir, unit.precision())
    }

    /// Blocking: parse the model and build `copies` sessions (see [`SessionPool`]; at most [`MAX_COPIES`], at least
    /// one) of every file of the unit.
    pub fn load_unit(&self, unit: &Unit, dir: &Path, copies: usize) -> Result<()> {
        let copies = copies.clamp(1, MAX_COPIES);
        for file in &unit.files {
            let path = dir.join(&file.source_path);
            let mut pool = Vec::with_capacity(copies);
            for _ in 0..copies {
                let session = match self.build(&path, self.providers(unit)) {
                    Ok(session) => session,
                    Err(first) => {
                        // An accelerator that cannot compile a graph (CoreML does this for some ops) must not
                        // make the model unusable: retry on the CPU.
                        tracing::warn!(
                            "{}: accelerated load failed ({first}); retrying on CPU",
                            path.display()
                        );
                        self.build(&path, vec![ep::CPU::default().build()])
                            .map_err(|e| {
                                anyhow::anyhow!(
                                    "loading {}: {e} (accelerated attempt: {first})",
                                    path.display()
                                )
                            })?
                    }
                };
                pool.push(session);
            }
            self.sessions
                .write()
                .entry(unit.id.clone())
                .or_default()
                .insert(file.key, Arc::new(SessionPool::new(pool)));
        }
        Ok(())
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

    pub fn session(&self, unit: &UnitId, key: FileKey) -> Option<SharedSession> {
        self.sessions.read().get(unit)?.get(&key).cloned()
    }

    pub fn unload_unit(&self, unit: &Unit) {
        self.sessions.write().remove(&unit.id);
    }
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
