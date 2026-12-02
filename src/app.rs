//! The state every part of the server shares.

use crate::{
    benchmark,
    config::Config,
    jobs, jobstore,
    options::VideoMemoryStrategy,
    preview,
    readiness::Readiness,
    settings::{RuntimeOptions, Settings},
    uploads::Uploads,
    workspace::Workspace,
};
use anyhow::{Context, Result};
use parking_lot::Mutex;
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

pub struct AppState {
    pub config: Config,
    /// Models, outputs and caches: what the processing workflows use.
    pub work: Workspace,
    pub readiness: Arc<Readiness>,
    pub jobs: Arc<jobs::Jobs>,
    pub uploads: Uploads,
    pub previews: preview::Caches,
    pub jobstore: Arc<jobstore::JobStore>,
    pub benchmark: benchmark::Benchmark,
    /// When loaded models are freed after a job. The other runtime options live where they are used (the engine's
    /// providers, the registry's download sources); this one is read when a job ends.
    video_memory_strategy: Mutex<VideoMemoryStrategy>,
    /// Open webcam sessions (models are not freed while one is streaming); see [`AppState::live_session`].
    live_sessions: AtomicUsize,
    /// Cancelled when the server is asked to stop: open streams end and running work is cancelled.
    shutdown: CancellationToken,
    /// Differs every time the server starts. The UI keeps uploads and settings that only lived in a previous server's
    /// memory; seeing a new instance tells it to send them again.
    pub instance: String,
}

impl AppState {
    /// Builds the state and returns it with the receiving end of the work queue (see [`jobs::worker`]).
    pub fn new(config: Config) -> Result<(Arc<Self>, mpsc::UnboundedReceiver<jobs::WorkKey>)> {
        let work = Workspace::new(&config)?;
        let readiness = Readiness::new(work.registry.clone(), work.engine.clone())?;
        let (jobs, queue) = jobs::Jobs::new();
        let app = Arc::new(Self {
            work,
            readiness,
            jobs,
            uploads: Uploads::new(config.uploads_dir())
                .context("cannot create the uploads folder")?,
            previews: preview::Caches::default(),
            jobstore: jobstore::JobStore::new(config.jobs_dir.clone())?,
            benchmark: benchmark::Benchmark::new(),
            video_memory_strategy: Mutex::new(RuntimeOptions::default().video_memory_strategy),
            live_sessions: AtomicUsize::new(0),
            shutdown: CancellationToken::new(),
            instance: new_instance(),
            config,
        });
        Ok((app, queue))
    }

    /// Register an open webcam session; it counts until the returned guard is dropped.
    pub fn live_session(self: &Arc<Self>) -> LiveSession {
        self.live_sessions.fetch_add(1, Ordering::Relaxed);
        LiveSession(self.clone())
    }

    pub fn video_memory_strategy(&self) -> VideoMemoryStrategy {
        *self.video_memory_strategy.lock()
    }

    pub fn has_live_sessions(&self) -> bool {
        self.live_sessions.load(Ordering::Relaxed) > 0
    }

    /// Ask everything to stop: open event streams and webcam sockets end (so the HTTP server can finish), running and
    /// queued work is cancelled (which stops the ffmpeg processes it started).
    pub fn begin_shutdown(&self) {
        self.shutdown.cancel();
        self.jobs.cancel_all();
    }

    /// Completes once [`AppState::begin_shutdown`] has been called.
    pub fn shutting_down(&self) -> impl std::future::Future<Output = ()> + Send + use<> {
        self.shutdown.clone().cancelled_owned()
    }

    /// Runtime options are global: they apply to the whole server, not to one run.
    pub fn apply_runtime(&self, runtime: &RuntimeOptions) {
        self.work
            .registry
            .set_download_providers(&runtime.download_providers);
        self.work
            .engine
            .set_memory_limit(u64::from(runtime.video_memory_limit));
        if self
            .work
            .engine
            .set_providers(&runtime.execution_providers, runtime.execution_device_id)
        {
            tracing::info!(
                "execution providers: {:?}",
                self.work.engine.providers_in_use()
            );
            self.readiness.reload_all();
        }
    }

    /// Apply the runtime options and start preparing the models these settings need.
    pub fn use_settings(self: &Arc<Self>, settings: Settings) {
        let units = settings.required_units();
        self.apply_runtime(&settings.runtime);
        *self.video_memory_strategy.lock() = settings.runtime.video_memory_strategy;
        self.readiness
            .require(units, settings.execution_thread_count);
    }
}

/// An open webcam session. Dropping it ends the session's claim on the loaded models.
pub struct LiveSession(Arc<AppState>);

impl Drop for LiveSession {
    fn drop(&mut self) {
        self.0.live_sessions.fetch_sub(1, Ordering::Relaxed);
    }
}

/// Process id and start time: unique enough to tell one run of the server from the next.
fn new_instance() -> String {
    let started = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    format!("{:x}-{started:x}", std::process::id())
}
