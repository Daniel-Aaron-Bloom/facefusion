//! The HTTP API and the embedded web UI.

use crate::{
    app::AppState,
    benchmark,
    blank::PathBufOrEmpty,
    client_id::ClientId,
    file_name::FileName,
    job_id::JobId,
    jobs::{self, WorkKey},
    jobstore::{self, StoreError},
    media::Media,
    options::{DownloadProvider, ExecutionProvider, JobStatus},
    preview,
    settings::Settings,
    video, webcam,
};
use axum::{
    Json, Router,
    body::Body,
    extract::{Path, Query, Request, State},
    http::{StatusCode, Uri, header},
    response::{
        IntoResponse, Response,
        sse::{Event, KeepAlive, Sse},
    },
    routing::{delete, get, post, put},
};
use futures_util::{Stream, StreamExt};
use rust_embed::RustEmbed;
use serde::{Deserialize, Serialize};
use std::{convert::Infallible, path::PathBuf, sync::Arc};
use tokio::{io::AsyncWriteExt, sync::watch};
use tokio_stream::wrappers::WatchStream;
use tower::ServiceExt;

#[derive(RustEmbed)]
#[folder = "web/"]
struct Assets;

type Shared = State<Arc<AppState>>;

/// What a handler can answer with besides its success value. The body is the message the UI shows.
#[derive(Debug, thiserror::Error)]
pub enum ApiError {
    #[error("{0}")]
    BadRequest(String),
    #[error("{0}")]
    NotFound(String),
    /// The thing exists but is in the wrong state for this (a job that already runs, a name that is taken).
    #[error("{0}")]
    Conflict(String),
    #[error("{0}")]
    Unprocessable(String),
    #[error("{0}")]
    Internal(String),
}

impl ApiError {
    fn bad(message: impl std::fmt::Display) -> Self {
        Self::BadRequest(message.to_string())
    }
}

/// An error nobody classified is the server's: the cases that are the caller's have their own types.
impl From<anyhow::Error> for ApiError {
    fn from(error: anyhow::Error) -> Self {
        Self::Internal(format!("{error:#}"))
    }
}

/// Reading or writing a file went wrong, or the body of a request broke off: the server's trouble, not the caller's.
impl From<std::io::Error> for ApiError {
    fn from(error: std::io::Error) -> Self {
        Self::Internal(error.to_string())
    }
}

impl From<axum::Error> for ApiError {
    fn from(error: axum::Error) -> Self {
        Self::Internal(error.to_string())
    }
}

impl From<tokio::task::JoinError> for ApiError {
    fn from(error: tokio::task::JoinError) -> Self {
        Self::Internal(error.to_string())
    }
}

impl From<StoreError> for ApiError {
    fn from(error: StoreError) -> Self {
        let message = error.to_string();
        match error {
            StoreError::NotFound(_) | StoreError::NoSuchStep(_) => Self::NotFound(message),
            StoreError::AlreadyExists(_) | StoreError::WrongState(_) => Self::Conflict(message),
            StoreError::Corrupt { .. } | StoreError::Io(_) | StoreError::Json(_) => {
                Self::Internal(message)
            }
        }
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let status = match self {
            Self::BadRequest(_) => StatusCode::BAD_REQUEST,
            Self::NotFound(_) => StatusCode::NOT_FOUND,
            Self::Conflict(_) => StatusCode::CONFLICT,
            Self::Unprocessable(_) => StatusCode::UNPROCESSABLE_ENTITY,
            Self::Internal(_) => StatusCode::INTERNAL_SERVER_ERROR,
        };
        (status, self.to_string()).into_response()
    }
}

type ApiResult<T = StatusCode> = Result<T, ApiError>;

const NO_CONTENT: ApiResult = Ok(StatusCode::NO_CONTENT);

pub fn router(app: Arc<AppState>) -> Router {
    Router::new()
        .route("/api/events", get(events))
        .route("/api/settings", put(put_settings))
        .route("/api/uploads/{id}", get(get_upload).put(put_upload))
        .route(
            "/api/recovery/{id}",
            get(get_recovery).post(keep_for_recovery),
        )
        .route("/api/preview", post(post_preview))
        .route("/api/faces", post(post_faces))
        .route("/api/webcam", get(webcam::socket))
        .route("/api/jobs", post(post_job))
        .route("/api/jobs/{id}", delete(dismiss_job))
        .route("/api/jobs/{id}/cancel", post(cancel_job))
        .route("/api/jobs/clear", post(clear_jobs))
        .route("/api/stored-jobs", get(list_stored).post(create_stored))
        .route("/api/stored-jobs/submit-all", post(submit_all_stored))
        .route("/api/stored-jobs/run-all", post(run_all_stored))
        .route("/api/stored-jobs/{id}", delete(delete_stored))
        .route("/api/stored-jobs/{id}/steps", post(add_stored_step))
        .route(
            "/api/stored-jobs/{id}/steps/{index}",
            delete(remove_stored_step),
        )
        .route("/api/stored-jobs/{id}/submit", post(submit_stored))
        .route("/api/stored-jobs/{id}/run", post(run_stored))
        .route("/api/stored-jobs/{id}/retry", post(retry_stored))
        .route("/api/job-files/{job}/{file}", get(get_job_file))
        .route("/api/benchmark", post(start_benchmark))
        .route("/api/outputs/{id}", get(get_output))
        .fallback(static_file)
        .with_state(app)
}

/// Listens on the configured address until the process ends. Model warm-up starts in the background once the
/// socket is bound, so the UI is reachable immediately.
pub async fn serve(
    app: Arc<AppState>,
    queue: tokio::sync::mpsc::UnboundedReceiver<WorkKey>,
) -> anyhow::Result<()> {
    let listener = tokio::net::TcpListener::bind(app.config.addr).await?;
    tracing::info!("listening on http://{}", listener.local_addr()?);
    app.use_settings(Settings::default());
    tokio::spawn(jobs::worker(app.clone(), queue));
    let stopping = app.clone();
    axum::serve(listener, router(app))
        .with_graceful_shutdown(async move {
            wait_for_signal().await;
            tracing::info!("shutting down");
            stopping.begin_shutdown();
        })
        .await?;
    Ok(())
}

/// Ctrl-C, or SIGTERM where there is one (what `docker stop` and service managers send).
async fn wait_for_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };
    #[cfg(unix)]
    let terminate = async {
        match tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()) {
            Ok(mut signal) => {
                signal.recv().await;
            }
            Err(_) => std::future::pending::<()>().await,
        }
    };
    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();
    tokio::select! { () = ctrl_c => {}, () = terminate => {} }
}

/// What this build supports, known to the page before its first paint (no round trip): `window.RUNTIME`.
#[derive(Serialize)]
struct BuildSupport {
    execution_providers: &'static [ExecutionProvider],
    /// The providers that can choose between several devices.
    device_providers: Vec<ExecutionProvider>,
    download_providers: &'static [DownloadProvider],
    /// The release, shown beside the name.
    version: &'static str,
    /// See [`page_version`].
    page: &'static str,
}

/// A digest of the page's files (all of `web/`). The server repeats it on the event stream, so a page left open across
/// a restart onto a different build can tell that it is out of date and offer a reload. Only the page's own files
/// count: a server change that leaves them alone does not need one.
fn page_version() -> &'static str {
    static VERSION: std::sync::LazyLock<String> = std::sync::LazyLock::new(|| {
        let mut paths: Vec<_> = Assets::iter().collect();
        paths.sort();
        // FNV-1a: stable across builds and toolchains, unlike `DefaultHasher`
        let mut digest: u64 = 0xcbf2_9ce4_8422_2325;
        for path in paths {
            let Some(file) = Assets::get(&path) else {
                continue;
            };
            for byte in path.bytes().chain(file.metadata.sha256_hash()) {
                digest = (digest ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3);
            }
        }
        format!("{digest:016x}")
    });
    &VERSION
}

fn build_support() -> BuildSupport {
    BuildSupport {
        version: env!("CARGO_PKG_VERSION"),
        page: page_version(),
        execution_providers: crate::engine::available_providers(),
        device_providers: ExecutionProvider::ALL
            .iter()
            .copied()
            .filter(|p| p.has_devices())
            .collect(),
        download_providers: DownloadProvider::ALL,
    }
}

impl BuildSupport {
    fn script(&self) -> String {
        // `<` is escaped so that no value could ever close the script element
        let json = serde_json::to_string(self)
            .unwrap_or_else(|_| "{}".into())
            .replace('<', "\\u003c");
        format!("<script>window.RUNTIME = {json};</script>")
    }
}

async fn static_file(uri: Uri) -> Response {
    let path = uri.path().trim_start_matches('/');
    let path = if path.is_empty() { "index.html" } else { path };
    let Some(file) = Assets::get(path) else {
        return StatusCode::NOT_FOUND.into_response();
    };
    let mut body = file.data.into_owned();
    if path == "index.html" {
        body = String::from_utf8_lossy(&body)
            .replace("<!--runtime-->", &build_support().script())
            .into_bytes();
    }
    (
        [
            (header::CONTENT_TYPE, file.metadata.mimetype().to_string()),
            (header::CACHE_CONTROL, "no-cache".into()),
        ],
        body,
    )
        .into_response()
}

/// Every change of `rx`, as a named server-sent event.
fn named<T: Serialize + Clone + Send + Sync + 'static>(
    name: &'static str,
    rx: watch::Receiver<T>,
) -> impl Stream<Item = Result<Event, axum::Error>> {
    WatchStream::new(rx).map(move |value| Event::default().event(name).json_data(&value))
}

/// One stream carries everything the UI needs to stay live: which server it is talking to (first), readiness, the job
/// list, stored jobs and the benchmark.
async fn events(State(app): Shared) -> Sse<impl Stream<Item = Result<Event, axum::Error>>> {
    let instance = Event::default()
        .event("server")
        .json_data(serde_json::json!({
            "instance": app.instance,
            "version": env!("CARGO_PKG_VERSION"),
            "page": page_version(),
        }));
    let streams = vec![
        named("readiness", app.readiness.subscribe()).boxed(),
        named("jobs", app.jobs.subscribe()).boxed(),
        named("stored", app.jobstore.subscribe()).boxed(),
        named("benchmark", app.benchmark.subscribe()).boxed(),
    ];
    let events = futures_util::stream::once(std::future::ready(instance))
        .chain(futures_util::stream::select_all(streams));
    // An event stream never ends by itself; it must not keep the server from stopping.
    Sse::new(events.take_until(app.shutting_down())).keep_alive(KeepAlive::default())
}

async fn put_settings(State(app): Shared, Json(settings): Json<Settings>) -> StatusCode {
    app.use_settings(settings);
    StatusCode::NO_CONTENT
}

/* ---------- uploads and outputs ---------- */

#[derive(Deserialize)]
struct UploadQuery {
    name: String,
    /// Keep the upload through server restarts under this recovery id (see [`crate::uploads`]).
    keep: Option<ClientId>,
}

/// What an upload turned out to be, as the UI is told.
#[derive(Serialize)]
#[serde(tag = "kind", rename_all = "lowercase")]
enum Uploaded {
    Image,
    Video { video: video::VideoMeta },
}

/// Streams the body to disk. Videos are probed before the upload is declared complete, so jobs and previews can rely
/// on the metadata.
async fn receive_upload(
    app: &Arc<AppState>,
    id: &ClientId,
    name: &str,
    path: PathBuf,
    body: Body,
) -> ApiResult<Uploaded> {
    let mut file = tokio::fs::File::create(&path).await?;
    let mut stream = body.into_data_stream();
    while let Some(chunk) = stream.next().await {
        file.write_all(&chunk?).await?;
    }
    file.flush().await?;

    let kind = if Media::of(name).is_video() {
        let probe_path = path.clone();
        let meta = tokio::task::spawn_blocking(move || video::probe(&probe_path))
            .await?
            .map_err(|e| ApiError::Unprocessable(format!("{e:#}")))?;
        app.work.videos.insert(id.clone(), meta.clone());
        Uploaded::Video { video: meta }
    } else {
        Uploaded::Image
    };
    app.uploads.complete(id, path, name.to_string());
    Ok(kind)
}

async fn put_upload(
    State(app): Shared,
    Path(id): Path<ClientId>,
    Query(q): Query<UploadQuery>,
    body: Body,
) -> ApiResult<Json<Uploaded>> {
    let ext = std::path::Path::new(&q.name)
        .extension()
        .and_then(|e| e.to_str())
        .filter(|e| e.chars().all(|c| c.is_ascii_alphanumeric()))
        .unwrap_or("bin");
    let path = app.uploads.dir.join(format!("{id}.{ext}"));
    match receive_upload(&app, &id, &q.name, path.clone(), body).await {
        Ok(kind) => {
            if let Some(recovery) = &q.keep
                && let Err(error) = app.uploads.keep(&id, recovery)
            {
                // the upload itself is fine; only a reload would lose it
                tracing::warn!("cannot keep upload {id}: {error}");
            }
            Ok(Json(kind))
        }
        Err(error) => {
            // whatever arrived of a broken upload is of no use to anyone
            let _ = tokio::fs::remove_file(&path).await;
            app.uploads.fail(&id, error.to_string());
            Err(error)
        }
    }
}

/// An upload's bytes, for a page that no longer has the file it picked (it reloaded and recovered its uploads).
async fn get_upload(State(app): Shared, Path(id): Path<ClientId>, req: Request) -> Response {
    match app.uploads.get(&id) {
        Some(upload) => serve_file(upload.path, req).await,
        None => StatusCode::NOT_FOUND.into_response(),
    }
}

/// The ids of the uploads kept under a recovery id that the server still has.
async fn get_recovery(State(app): Shared, Path(id): Path<ClientId>) -> Json<Vec<ClientId>> {
    Json(app.uploads.recover(&id))
}

#[derive(Deserialize)]
struct KeepRequest {
    ids: Vec<ClientId>,
}

/// Keep uploads that already arrived under a recovery id, for a page about to reload; answers the ids that were kept.
async fn keep_for_recovery(
    State(app): Shared,
    Path(id): Path<ClientId>,
    Json(req): Json<KeepRequest>,
) -> Json<Vec<ClientId>> {
    let uploads = app.clone();
    let kept = tokio::task::spawn_blocking(move || uploads.uploads.keep_all(&req.ids, &id))
        .await
        .unwrap_or_default();
    Json(kept)
}

async fn post_job(State(app): Shared, Json(req): Json<jobs::JobRequest>) -> StatusCode {
    app.jobs.submit(req);
    StatusCode::ACCEPTED
}

async fn cancel_job(State(app): Shared, Path(key): Path<WorkKey>) -> StatusCode {
    app.jobs.cancel(&key);
    StatusCode::NO_CONTENT
}

async fn dismiss_job(State(app): Shared, Path(key): Path<WorkKey>) -> StatusCode {
    app.jobs.dismiss(&key);
    StatusCode::NO_CONTENT
}

async fn clear_jobs(State(app): Shared) -> StatusCode {
    app.jobs.clear_finished();
    StatusCode::NO_CONTENT
}

/// Served with `ServeFile` so browsers can seek inside videos (HTTP range requests).
async fn serve_file(path: PathBuf, req: Request) -> Response {
    match tower_http::services::ServeFile::new(path)
        .oneshot(req)
        .await
    {
        Ok(response) => response.map(Body::new),
        Err(_) => StatusCode::INTERNAL_SERVER_ERROR.into_response(),
    }
}

async fn get_output(State(app): Shared, Path(name): Path<FileName>, req: Request) -> Response {
    serve_file(app.work.outputs_dir().join(name), req).await
}

/// Progressive preview: newline-delimited JSON, one object per tier. Dropping the connection cancels it.
async fn post_preview(State(app): Shared, Json(req): Json<preview::Request>) -> Response {
    let (tx, rx) = tokio::sync::mpsc::channel::<String>(8);
    tokio::spawn(preview::run(app, req, tx));
    let stream = tokio_stream::wrappers::ReceiverStream::new(rx).map(Ok::<_, Infallible>);
    (
        [
            (header::CONTENT_TYPE, "application/x-ndjson"),
            (header::CACHE_CONTROL, "no-store"),
        ],
        Body::from_stream(stream),
    )
        .into_response()
}

/// The faces in the sources and in the previewed frame, and which source face goes on which target face.
async fn post_faces(
    State(app): Shared,
    Json(req): Json<preview::FacesRequest>,
) -> ApiResult<Json<preview::Report>> {
    Ok(Json(preview::inspect(app, req).await?))
}

/* ---------- job manager ---------- */

async fn list_stored(State(app): Shared) -> Json<jobstore::Listing> {
    Json(app.jobstore.list())
}

#[derive(Deserialize)]
struct CreateStored {
    /// Blank means "pick one for me".
    #[serde(default, deserialize_with = "crate::blank::none_if_blank")]
    id: Option<JobId>,
}

/// The job a `POST` created.
#[derive(Serialize)]
struct Created {
    id: JobId,
}

async fn create_stored(
    State(app): Shared,
    Json(req): Json<CreateStored>,
) -> ApiResult<Json<Created>> {
    let id = req.id.unwrap_or_else(|| JobId::suggest("job"));
    app.jobstore.create(&id)?;
    Ok(Json(Created { id }))
}

/// Where a new step goes in a stored job. On the wire: `mode`, plus the `index` of the step it refers to.
#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(tag = "mode", rename_all = "lowercase")]
enum Placement {
    /// After the last step.
    Add,
    /// Before the step at `index`.
    Insert { index: usize },
    /// Another run over the output of the step at `index` (so it needs no target of its own).
    Remix { index: usize },
}

#[derive(Deserialize)]
struct StepRequest {
    #[serde(flatten)]
    placement: Placement,
    #[serde(default)]
    source_ids: Vec<ClientId>,
    target_id: Option<ClientId>,
    settings: Settings,
    #[serde(default)]
    output_path: PathBufOrEmpty,
}

/// Steps keep their own copy of an input, so the upload can be cleaned up and the job still runs later.
async fn adopt_upload(
    app: &AppState,
    job: &JobId,
    upload: &ClientId,
    what: &str,
) -> ApiResult<PathBuf> {
    let uploaded = app
        .uploads
        .wait(upload)
        .await
        .map_err(|e| ApiError::bad(format!("{what} upload failed: {e}")))?;
    Ok(app
        .jobstore
        .adopt_file(job, &uploaded.path, &uploaded.name)?)
}

async fn add_stored_step(
    State(app): Shared,
    Path(id): Path<JobId>,
    Json(req): Json<StepRequest>,
) -> ApiResult {
    let mut source_paths = Vec::new();
    for upload in &req.source_ids {
        source_paths.push(adopt_upload(&app, &id, upload, "source").await?);
    }
    let target_path = match (&req.target_id, req.placement) {
        (_, Placement::Remix { .. }) => PathBuf::new(), // filled in from the step being remixed
        (Some(upload), _) => adopt_upload(&app, &id, upload, "target").await?,
        (None, _) => return Err(ApiError::bad("a step needs a target")),
    };
    let args = jobstore::StepArgs {
        settings: req.settings,
        source_paths,
        target_path,
        output_path: req.output_path,
    };
    match req.placement {
        Placement::Add => app.jobstore.add_step(&id, args)?,
        Placement::Insert { index } => app.jobstore.insert_step(&id, index, args)?,
        Placement::Remix { index } => app.jobstore.remix_step(&id, index, args)?,
    }
    NO_CONTENT
}

async fn remove_stored_step(
    State(app): Shared,
    Path((id, index)): Path<(JobId, usize)>,
) -> ApiResult {
    app.jobstore.remove_step(&id, index)?;
    NO_CONTENT
}

async fn submit_stored(State(app): Shared, Path(id): Path<JobId>) -> ApiResult {
    app.jobstore.submit(&id)?;
    NO_CONTENT
}

async fn submit_all_stored(State(app): Shared) -> ApiResult {
    let errors: Vec<String> = app
        .jobstore
        .ids(JobStatus::Drafted)
        .into_iter()
        .filter_map(|id| app.jobstore.submit(&id).err().map(|e| format!("{id}: {e}")))
        .collect();
    if errors.is_empty() {
        NO_CONTENT
    } else {
        Err(ApiError::bad(errors.join("; ")))
    }
}

async fn run_stored(State(app): Shared, Path(id): Path<JobId>) -> ApiResult {
    if !app.jobstore.is_queued(&id) {
        return Err(ApiError::Conflict("only queued jobs can run".into()));
    }
    if app.jobs.is_active(&WorkKey::Stored(id.clone())) {
        return Err(ApiError::Conflict("this job is already running".into()));
    }
    app.jobs.submit_stored(&id);
    Ok(StatusCode::ACCEPTED)
}

async fn run_all_stored(State(app): Shared) -> StatusCode {
    for id in app.jobstore.ids(JobStatus::Queued) {
        if !app.jobs.is_active(&WorkKey::Stored(id.clone())) {
            app.jobs.submit_stored(&id);
        }
    }
    StatusCode::ACCEPTED
}

async fn retry_stored(State(app): Shared, Path(id): Path<JobId>) -> ApiResult {
    app.jobstore.retry(&id)?;
    app.jobs.submit_stored(&id);
    Ok(StatusCode::ACCEPTED)
}

async fn delete_stored(State(app): Shared, Path(id): Path<JobId>) -> ApiResult {
    if app.jobs.is_active(&WorkKey::Stored(id.clone())) {
        return Err(ApiError::Conflict(
            "cancel the running job before deleting it".into(),
        ));
    }
    app.jobstore.delete(&id)?;
    NO_CONTENT
}

async fn get_job_file(
    State(app): Shared,
    Path((job, file)): Path<(JobId, FileName)>,
    req: Request,
) -> Response {
    serve_file(app.jobstore.outputs_dir(&job).join(file), req).await
}

/* ---------- benchmark ---------- */

async fn start_benchmark(State(app): Shared, Json(req): Json<benchmark::Request>) -> ApiResult {
    if app.jobs.is_active(&WorkKey::Benchmark) {
        return Err(ApiError::Conflict("a benchmark is already running".into()));
    }
    app.jobs.submit_benchmark(req);
    Ok(StatusCode::ACCEPTED)
}
