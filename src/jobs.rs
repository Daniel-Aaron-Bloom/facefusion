//! The run queue. Submitting never blocks: work is accepted immediately and then waits, in order,
//! for its uploads and for the model units it needs before it starts running.
//!
//! Three kinds of work share the one worker (so they never fight over the GPU):
//! * `Run`       – an instant run from the UI (uploads + settings)
//! * `Stored`    – a persistent job from the job manager
//! * `Benchmark` – a benchmark pass

use crate::{
    AppState, benchmark,
    client_id::ClientId,
    control::Control,
    error::{CancellationToken, Cancelled, RunError},
    file_name::FileName,
    job_id::JobId,
    media::Media,
    options::JobKind,
    pipeline,
    readiness::Readiness,
    settings::Settings,
    unit_id::UnitId,
};
use serde::{Deserialize, Serialize};
use std::{fmt, str::FromStr, sync::Arc};
use tokio::sync::{mpsc, watch};

/// Where a card is in its life, and what is known at that point: a card that is not running has no progress, only a
/// finished one has an output, only a failed one an error. On the wire `status` names the state and the fields it
/// carries sit next to it.
#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum State {
    Queued,
    WaitingUploads,
    WaitingModels,
    Running {
        /// 0..=1
        progress: f32,
        message: String,
    },
    Done {
        /// The file the work produced, if it produces one.
        output: Option<FileName>,
    },
    Failed {
        error: String,
    },
    Cancelled,
}

impl State {
    /// Still going to run, or running: a retry has to wait and a cancel still means something.
    fn is_active(&self) -> bool {
        self.is_waiting() || matches!(self, Self::Running { .. })
    }

    /// Accepted but not started.
    fn is_waiting(&self) -> bool {
        matches!(
            self,
            Self::Queued | Self::WaitingUploads | Self::WaitingModels
        )
    }

    fn is_finished(&self) -> bool {
        matches!(
            self,
            Self::Done { .. } | Self::Failed { .. } | Self::Cancelled
        )
    }

    fn running() -> Self {
        Self::Running {
            progress: 0.0,
            message: "processing".into(),
        }
    }
}

/// Which piece of work a card in the queue stands for. On the wire it is one string: the browser's own id for a run,
/// `job:<id>` for a stored job and `benchmark` for the benchmark (so a run cannot be given the id `benchmark`).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum WorkKey {
    Run(ClientId),
    Stored(JobId),
    Benchmark,
}

impl WorkKey {
    fn kind(&self) -> JobKind {
        match self {
            Self::Run(_) => JobKind::Run,
            Self::Stored(_) => JobKind::Job,
            Self::Benchmark => JobKind::Benchmark,
        }
    }

    /// Server-side label for work the client did not name itself.
    fn label(&self) -> Option<String> {
        match self {
            Self::Run(_) => None,
            Self::Stored(id) => Some(id.to_string()),
            Self::Benchmark => Some("Benchmark".into()),
        }
    }
}

impl fmt::Display for WorkKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Run(id) => id.fmt(f),
            Self::Stored(id) => write!(f, "job:{id}"),
            Self::Benchmark => f.write_str("benchmark"),
        }
    }
}

#[derive(Debug, thiserror::Error)]
#[error("not the id of a run, a stored job or the benchmark")]
pub struct UnknownWork;

impl FromStr for WorkKey {
    type Err = UnknownWork;

    fn from_str(s: &str) -> Result<Self, UnknownWork> {
        if s == "benchmark" {
            return Ok(Self::Benchmark);
        }
        match s.strip_prefix("job:") {
            Some(id) => id.parse().map(Self::Stored).map_err(|_| UnknownWork),
            None => s.parse().map(Self::Run).map_err(|_| UnknownWork),
        }
    }
}

impl Serialize for WorkKey {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_str(self)
    }
}

impl<'de> Deserialize<'de> for WorkKey {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        String::deserialize(d)?
            .parse()
            .map_err(serde::de::Error::custom)
    }
}

#[derive(Clone, Debug, Deserialize)]
pub struct JobRequest {
    /// Client-chosen id so the UI can show the job before the server answers.
    pub id: ClientId,
    pub source_ids: Vec<ClientId>,
    pub target_id: ClientId,
    pub settings: Settings,
}

/// What the UI is told about a card.
#[derive(Clone, Debug, Serialize)]
pub struct JobView {
    pub id: WorkKey,
    pub kind: JobKind,
    pub name: Option<String>,
    #[serde(flatten)]
    pub state: State,
}

impl JobView {
    fn new(id: WorkKey) -> Self {
        Self {
            state: State::Queued,
            kind: id.kind(),
            name: id.label(),
            id,
        }
    }

    fn cancelled(&mut self) {
        self.state = State::Cancelled;
    }

    fn failed(&mut self, error: String) {
        self.state = State::Failed { error };
    }

    /// Progress of the work being done; a card that is not running (it was cancelled meanwhile) ignores it.
    fn progress(&mut self, fraction: f32, text: &str) {
        if let State::Running { progress, message } = &mut self.state {
            *progress = fraction;
            *message = text.to_string();
        }
    }
}

enum Work {
    Run(JobRequest),
    Stored(JobId),
    Benchmark(benchmark::Request),
}

impl Work {
    fn key(&self) -> WorkKey {
        match self {
            Self::Run(req) => WorkKey::Run(req.id.clone()),
            Self::Stored(id) => WorkKey::Stored(id.clone()),
            Self::Benchmark(_) => WorkKey::Benchmark,
        }
    }
}

/// A card and what it takes to run it. Only the card is serialised.
#[derive(Clone, Serialize)]
pub struct Job {
    #[serde(flatten)]
    view: JobView,
    #[serde(skip)]
    work: Arc<Work>,
    #[serde(skip)]
    cancel: CancellationToken,
}

impl Job {
    /// Ask the work to stop; a card that has not started has nothing that will report back, so it is cancelled at once.
    fn stop(&mut self) {
        self.cancel.cancel();
        if self.view.state.is_waiting() {
            self.view.cancelled();
        }
    }
}

/// The most recent entry for `key` (a finished card is replaced when the same work is submitted again).
fn latest<'a>(jobs: &'a mut [Job], key: &WorkKey) -> Option<&'a mut Job> {
    jobs.iter_mut().rev().find(|j| j.view.id == *key)
}

/// The list of cards lives in the watch channel: it is both the state and what the UI is sent.
pub struct Jobs {
    jobs: watch::Sender<Vec<Job>>,
    queue: mpsc::UnboundedSender<WorkKey>,
}

impl Jobs {
    pub fn new() -> (Arc<Self>, mpsc::UnboundedReceiver<WorkKey>) {
        let (queue, rx) = mpsc::unbounded_channel();
        (
            Arc::new(Self {
                jobs: watch::channel(Vec::new()).0,
                queue,
            }),
            rx,
        )
    }

    pub fn subscribe(&self) -> watch::Receiver<Vec<Job>> {
        self.jobs.subscribe()
    }

    fn push(&self, work: Work) {
        let key = work.key();
        self.jobs.send_modify(|jobs| {
            // re-running something (retry, another benchmark) replaces its finished card
            jobs.retain(|j| j.view.id != key || j.view.state.is_active());
            jobs.push(Job {
                view: JobView::new(key.clone()),
                work: Arc::new(work),
                cancel: CancellationToken::new(),
            });
        });
        let _ = self.queue.send(key);
    }

    pub fn submit(&self, req: JobRequest) {
        self.push(Work::Run(req));
    }

    pub fn submit_stored(&self, id: &JobId) {
        self.push(Work::Stored(id.clone()));
    }

    pub fn submit_benchmark(&self, req: benchmark::Request) {
        self.push(Work::Benchmark(req));
    }

    pub fn is_active(&self, key: &WorkKey) -> bool {
        self.jobs
            .borrow()
            .iter()
            .any(|j| j.view.id == *key && j.view.state.is_active())
    }

    pub fn cancel(&self, key: &WorkKey) {
        self.jobs.send_if_modified(|jobs| {
            let Some(job) = latest(jobs, key) else {
                return false;
            };
            job.stop();
            true
        });
    }

    /// Cancel everything that has not finished (the server is stopping).
    pub fn cancel_all(&self) {
        self.jobs.send_modify(|jobs| {
            for job in jobs.iter_mut().filter(|j| j.view.state.is_active()) {
                job.stop();
            }
        });
    }

    /// Remove the finished card(s) for `key`; one still waiting or running stays (cancel it first).
    pub fn dismiss(&self, key: &WorkKey) {
        self.jobs.send_if_modified(|jobs| {
            let before = jobs.len();
            jobs.retain(|j| j.view.id != *key || !j.view.state.is_finished());
            jobs.len() != before
        });
    }

    pub fn clear_finished(&self) {
        self.jobs
            .send_modify(|jobs| jobs.retain(|j| !j.view.state.is_finished()));
    }

    fn update(&self, key: &WorkKey, f: impl FnOnce(&mut JobView)) {
        self.jobs
            .send_if_modified(|jobs| latest(jobs, key).map(|job| f(&mut job.view)).is_some());
    }

    fn fail(&self, key: &WorkKey, message: String) {
        self.update(key, |v| v.failed(message));
    }

    fn cancelled(&self, key: &WorkKey) {
        self.update(key, JobView::cancelled);
    }

    /// What to run for `key`, unless its card was cancelled while it waited in the queue.
    fn take(&self, key: &WorkKey) -> Option<(Arc<Work>, CancellationToken)> {
        let jobs = self.jobs.borrow();
        let job = jobs.iter().rev().find(|j| j.view.id == *key)?;
        (job.view.state != State::Cancelled).then(|| (job.work.clone(), job.cancel.clone()))
    }
}

/// One worker, FIFO. Everything a job waits on is awaited here, off the request path.
pub async fn worker(app: Arc<AppState>, mut rx: mpsc::UnboundedReceiver<WorkKey>) {
    while let Some(key) = rx.recv().await {
        let Some((work, cancel)) = app.jobs.take(&key) else {
            continue;
        };
        match &*work {
            Work::Run(req) => run_job(&app, req, cancel).await,
            Work::Stored(job_id) => run_stored(&app, &key, job_id, cancel).await,
            Work::Benchmark(req) => run_benchmark(&app, &key, req.clone(), cancel).await,
        }
    }
}

async fn wait_models(
    readiness: &Readiness,
    units: &[UnitId],
    cancel: &CancellationToken,
) -> anyhow::Result<()> {
    tokio::select! {
        r = readiness.wait_ready(units) => r,
        () = cancel.cancelled() => Err(Cancelled.into()),
    }
}

/// Wait for models, mark the view running, run `work` on a blocking thread, and record how it ended.
async fn execute(
    app: &Arc<AppState>,
    key: &WorkKey,
    units: Vec<UnitId>,
    cancel: CancellationToken,
    work: impl FnOnce(Arc<AppState>, Control) -> Result<Option<FileName>, RunError> + Send + 'static,
) {
    let jobs = &app.jobs;
    app.readiness.ensure(units.clone());
    jobs.update(key, |v| v.state = State::WaitingModels);
    if let Err(e) = wait_models(&app.readiness, &units, &cancel).await {
        return if cancel.is_cancelled() {
            jobs.cancelled(key);
        } else {
            jobs.fail(key, format!("{e:#}"));
        };
    }
    if cancel.is_cancelled() {
        return jobs.cancelled(key);
    }
    jobs.update(key, |v| v.state = State::running());

    let (app_on_thread, key_on_thread, cancel_on_thread) =
        (app.clone(), key.clone(), cancel.clone());
    let result = tokio::task::spawn_blocking(move || {
        let report = |fraction: f32, message: &str| {
            app_on_thread
                .jobs
                .update(&key_on_thread, |view| view.progress(fraction, message));
        };
        work(
            app_on_thread.clone(),
            Control::new(&cancel_on_thread, &report),
        )
    })
    .await;

    // free models according to `video_memory_strategy`, unless a live webcam session is still using them
    if !app.has_live_sessions() {
        let strategy = app.video_memory_strategy();
        app.readiness.release(strategy, &units);
    }

    match result {
        Ok(Ok(output)) => jobs.update(key, |v| v.state = State::Done { output }),
        Ok(Err(RunError::Cancelled(_))) => jobs.cancelled(key),
        // the user stopped it and something else gave way on the way out (a killed ffmpeg, a closed pipe)
        Ok(Err(e)) if cancel.is_cancelled() => {
            tracing::info!("{key} cancelled: {e}");
            jobs.cancelled(key);
        }
        Ok(Err(e)) => jobs.fail(key, e.to_string()),
        Err(e) => jobs.fail(key, e.to_string()),
    }
}

async fn run_job(app: &Arc<AppState>, req: &JobRequest, cancel: CancellationToken) {
    let key = WorkKey::Run(req.id.clone());

    // Kick model preparation off immediately; uploads and downloads overlap.
    let units = req.settings.job_units();
    app.readiness.ensure(units.clone());

    app.jobs.update(&key, |v| v.state = State::WaitingUploads);
    let mut sources = Vec::new();
    for id in &req.source_ids {
        match app.uploads.wait(id).await {
            Ok(upload) => sources.push(upload.path),
            Err(e) => return app.jobs.fail(&key, format!("source upload failed: {e}")),
        }
    }
    let (target, target_name) = match app.uploads.wait(&req.target_id).await {
        Ok(upload) => (upload.path, upload.name),
        Err(e) => return app.jobs.fail(&key, format!("target upload failed: {e}")),
    };
    if cancel.is_cancelled() {
        return;
    }

    let (settings, run_id, media) = (
        req.settings.clone(),
        FileName::from(&req.id),
        Media::of(&target_name).written_as(req.settings.output.format),
    );
    execute(app, &key, units, cancel, move |app, control| {
        let request = pipeline::RunRequest {
            settings: &settings,
            sources: &sources,
            target: &target,
            media,
            run_id: &run_id,
        };
        pipeline::run(&app.work, &request, control).map(Some)
    })
    .await;
}

async fn run_stored(app: &Arc<AppState>, key: &WorkKey, job_id: &JobId, cancel: CancellationToken) {
    let units = match app.jobstore.required_units(job_id) {
        Ok(u) => u,
        Err(e) => return app.jobs.fail(key, format!("{e:#}")),
    };
    let job_id = job_id.clone();
    execute(app, key, units, cancel, move |app, control| {
        app.jobstore
            .run(&app, &job_id, control)
            .map(|()| None)
            .map_err(RunError::from)
    })
    .await;
}

async fn run_benchmark(
    app: &Arc<AppState>,
    key: &WorkKey,
    req: benchmark::Request,
    cancel: CancellationToken,
) {
    let units = req.settings.job_units();
    // the clips come first, over the network, while the card still says "queued"
    let fetched = tokio::select! {
        fetched = benchmark::fetch_examples(app, &req) => fetched,
        () = cancel.cancelled() => Err(Cancelled.into()),
    };
    let examples = match fetched.map_err(RunError::from) {
        Ok(examples) => examples,
        Err(RunError::Cancelled(_)) => {
            app.benchmark.finish(None);
            return app.jobs.cancelled(key);
        }
        Err(e) => {
            app.benchmark.finish(Some(e.to_string()));
            return app.jobs.fail(key, e.to_string());
        }
    };
    execute(app, key, units, cancel, move |app, control| {
        benchmark::run(&app, &req, &examples, control)
            .map(|()| None)
            .map_err(RunError::from)
    })
    .await;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keys_round_trip_through_their_wire_string() {
        for text in ["6f1c2a9e-0b1d", "job:nightly_2026", "benchmark"] {
            let key: WorkKey = text.parse().unwrap();
            assert_eq!(key.to_string(), text);
            assert_eq!(serde_json::to_string(&key).unwrap(), format!("\"{text}\""));
        }
        assert_eq!(
            "benchmark".parse::<WorkKey>().unwrap().kind(),
            JobKind::Benchmark
        );
        for bad in ["", "job:", "job:../x", "../x", "a b"] {
            assert!(bad.parse::<WorkKey>().is_err(), "{bad:?} must be refused");
        }
    }

    #[test]
    fn a_waiting_job_can_be_cancelled_and_is_then_skipped() {
        let (jobs, _queue) = Jobs::new();
        let id: JobId = "nightly".parse().unwrap();
        let key = WorkKey::Stored(id.clone());
        jobs.submit_stored(&id);
        assert!(jobs.is_active(&key));
        assert!(jobs.take(&key).is_some());

        jobs.cancel(&key);
        assert!(!jobs.is_active(&key));
        assert!(
            jobs.take(&key).is_none(),
            "a card cancelled in the queue must not start"
        );
        let cards = serde_json::to_value(&*jobs.subscribe().borrow()).unwrap();
        assert_eq!(cards[0]["id"], "job:nightly");
        assert_eq!(cards[0]["status"], "cancelled");
        assert!(
            cards[0].get("progress").is_none(),
            "a card that never ran has no progress"
        );
        assert_eq!(cards[0]["kind"], "job");
        assert_eq!(cards[0]["name"], "nightly");
        assert!(cards[0].get("work").is_none());
    }

    #[test]
    fn dismissing_removes_a_finished_card_but_never_an_active_one() {
        let (jobs, _queue) = Jobs::new();
        let id: JobId = "a".parse().unwrap();
        let key = WorkKey::Stored(id.clone());
        jobs.submit_stored(&id);
        jobs.dismiss(&key);
        assert_eq!(jobs.subscribe().borrow().len(), 1, "still queued");
        jobs.fail(&key, "boom".into());
        jobs.dismiss(&key);
        assert!(jobs.subscribe().borrow().is_empty());
    }

    #[test]
    fn submitting_again_replaces_a_finished_card_but_not_a_running_one() {
        let (jobs, _queue) = Jobs::new();
        let id: JobId = "a".parse().unwrap();
        let key = WorkKey::Stored(id.clone());
        jobs.submit_stored(&id);
        jobs.fail(&key, "boom".into());
        jobs.submit_stored(&id);
        assert_eq!(jobs.subscribe().borrow().len(), 1);
        jobs.update(&key, |v| v.state = State::running());
        jobs.submit_stored(&id);
        assert_eq!(jobs.subscribe().borrow().len(), 2);
    }

    /// `web/app.js` reads `status` and then only the fields that state has.
    #[test]
    fn a_card_carries_what_its_state_knows() {
        let wire = |state: State| {
            serde_json::to_value(JobView {
                state,
                ..JobView::new(WorkKey::Benchmark)
            })
            .unwrap()
        };
        assert_eq!(wire(State::WaitingModels)["status"], "waiting_models");
        let running = wire(State::Running {
            progress: 0.5,
            message: "swapping".into(),
        });
        assert_eq!(
            (
                &running["status"],
                &running["progress"],
                &running["message"]
            ),
            (&"running".into(), &0.5.into(), &"swapping".into())
        );
        assert_eq!(
            wire(State::Done {
                output: Some("a.png".parse().unwrap())
            })["output"],
            "a.png"
        );
        assert_eq!(
            wire(State::Failed {
                error: "boom".into()
            })["error"],
            "boom"
        );
        assert!(wire(State::Cancelled).get("error").is_none());

        let mut view = JobView::new(WorkKey::Benchmark);
        view.progress(0.9, "late");
        assert_eq!(
            view.state,
            State::Queued,
            "progress of work that is not running is dropped"
        );
    }
}
