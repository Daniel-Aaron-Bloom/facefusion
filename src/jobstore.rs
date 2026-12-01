//! Persistent jobs.
//!
//! A job is an ordered list of steps (each step: sources, target, settings, optional output path).
//! Jobs live as one JSON file each under `.jobs/<status>/<id>.json` and move between the status
//! folders `drafted → queued → completed | failed`. Input files are
//! linked/copied into `.jobs/files/<id>/` when a step is added so a job survives restarts.

use crate::{
    AppState,
    blank::PathBufOrEmpty,
    control::Control,
    ffmpeg::Args,
    file_name::FileName,
    job_id::JobId,
    media::Media,
    options::{JobStatus, StepStatus},
    pipeline,
    settings::Settings,
    unit_id::UnitId,
};
use anyhow::{Context, Result, bail};
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use std::{
    path::{Path, PathBuf},
    sync::Arc,
};
use tokio::sync::watch;

/// Why a command on a stored job was refused. The server answers each kind differently.
#[derive(Debug, thiserror::Error)]
pub enum StoreError {
    #[error("no job called {0}")]
    NotFound(JobId),
    #[error("a job called {0} already exists")]
    AlreadyExists(JobId),
    /// The job is in the wrong state for the command (it says which).
    #[error("{0}")]
    WrongState(&'static str),
    #[error("step {0} does not exist")]
    NoSuchStep(usize),
    #[error("job {id} is corrupt: {source}")]
    Corrupt {
        id: JobId,
        source: serde_json::Error,
    },
    #[error(transparent)]
    Io(#[from] std::io::Error),
    #[error(transparent)]
    Json(#[from] serde_json::Error),
}

type StoreResult<T = ()> = Result<T, StoreError>;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct StepArgs {
    #[serde(flatten)]
    pub settings: Settings,
    pub source_paths: Vec<PathBuf>,
    pub target_path: PathBuf,
    /// Where finished output goes: a file (steps sharing it are joined) or a directory.
    #[serde(default)]
    pub output_path: PathBufOrEmpty,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Step {
    pub args: StepArgs,
    pub status: StepStatus,
    /// File name of the step's result inside `.jobs/outputs/<job>/`.
    #[serde(default)]
    pub output: Option<FileName>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Job {
    pub version: Version,
    pub date_created: Timestamp,
    pub date_updated: Option<Timestamp>,
    pub steps: Vec<Step>,
}

#[derive(Clone, Debug, Serialize)]
pub struct StepSummary {
    pub index: usize,
    pub status: StepStatus,
    pub processors: Vec<crate::options::Processor>,
    pub target_name: String,
    pub source_names: Vec<String>,
    /// For display only, so a path that is not valid UTF-8 is shown lossily rather than failing the listing.
    pub output_path: Option<String>,
    /// Name to fetch from `/api/job-files/<job>/<name>`.
    pub output: Option<FileName>,
}

#[derive(Clone, Debug, Serialize)]
pub struct JobSummary {
    pub id: JobId,
    pub status: JobStatus,
    pub date_created: Timestamp,
    pub date_updated: Option<Timestamp>,
    pub steps: Vec<StepSummary>,
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct Listing {
    pub drafted: Vec<JobSummary>,
    pub queued: Vec<JobSummary>,
    pub completed: Vec<JobSummary>,
    pub failed: Vec<JobSummary>,
}

pub struct JobStore {
    root: PathBuf,
    /// The job folders: reachable only through this lock, so two operations on them never interleave.
    folders: Mutex<Folders>,
    tx: watch::Sender<Listing>,
}

/// The status folders on disk and the job files in them.
struct Folders {
    root: PathBuf,
}

/// A moment with its UTC offset, written as RFC 3339 (what Python's `datetime.isoformat()` produced for these files).
pub type Timestamp = chrono::DateTime<chrono::FixedOffset>;

/// The layout version of a job file. There is one; a file that names another is refused instead of misread.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Version {
    #[serde(rename = "1")]
    V1,
}

fn now() -> Timestamp {
    chrono::Local::now().fixed_offset()
}

/// File name for display; files adopted by a job are stored as `<nanos>-<original name>`.
fn file_name(path: &Path) -> String {
    let name = path
        .file_name()
        .unwrap_or(path.as_os_str())
        .to_string_lossy()
        .into_owned();
    match name.split_once('-') {
        Some((prefix, rest)) if prefix.len() > 12 && prefix.chars().all(|c| c.is_ascii_digit()) => {
            rest.to_string()
        }
        _ => name,
    }
}

impl Folders {
    fn path(&self, status: JobStatus, id: &JobId) -> PathBuf {
        self.root.join(status.as_str()).join(format!("{id}.json"))
    }

    fn find(&self, id: &JobId) -> Option<(JobStatus, PathBuf)> {
        JobStatus::ALL.iter().find_map(|&s| {
            let p = self.path(s, id);
            p.is_file().then_some((s, p))
        })
    }

    fn read(&self, id: &JobId) -> StoreResult<(JobStatus, Job)> {
        let (status, path) = self
            .find(id)
            .ok_or_else(|| StoreError::NotFound(id.clone()))?;
        let job = serde_json::from_slice(&std::fs::read(&path)?).map_err(|source| {
            StoreError::Corrupt {
                id: id.clone(),
                source,
            }
        })?;
        Ok((status, job))
    }

    /// Atomic write (temp file + rename) so a crash never leaves half a job behind.
    fn write(&self, status: JobStatus, id: &JobId, job: &mut Job) -> StoreResult {
        job.date_updated = Some(now());
        let path = self.path(status, id);
        let tmp = path.with_extension("json.tmp");
        std::fs::write(&tmp, serde_json::to_vec_pretty(job)?)?;
        std::fs::rename(&tmp, &path)?;
        Ok(())
    }

    fn move_to(&self, id: &JobId, from: JobStatus, to: JobStatus) -> StoreResult {
        std::fs::rename(self.path(from, id), self.path(to, id))?;
        Ok(())
    }

    fn list(&self) -> Listing {
        let mut listing = Listing::default();
        for status in JobStatus::ALL.iter().copied() {
            let mut entries: Vec<(std::time::SystemTime, JobId)> =
                std::fs::read_dir(self.root.join(status.as_str()))
                    .into_iter()
                    .flatten()
                    .flatten()
                    .filter(|e| e.path().extension().is_some_and(|x| x == "json"))
                    .filter_map(|e| {
                        Some((
                            e.metadata().ok()?.modified().ok()?,
                            e.path().file_stem()?.to_str()?.parse().ok()?,
                        ))
                    })
                    .collect();
            entries.sort(); // oldest first (modification time)
            let jobs: Vec<JobSummary> = entries
                .into_iter()
                .filter_map(|(_, id)| {
                    let job: Job =
                        serde_json::from_slice(&std::fs::read(self.path(status, &id)).ok()?)
                            .ok()?;
                    Some(JobStore::summarize(&id, status, &job))
                })
                .collect();
            match status {
                JobStatus::Drafted => listing.drafted = jobs,
                JobStatus::Queued => listing.queued = jobs,
                JobStatus::Completed => listing.completed = jobs,
                JobStatus::Failed => listing.failed = jobs,
            }
        }
        listing
    }
}

impl JobStore {
    pub fn new(root: PathBuf) -> Result<Arc<Self>> {
        for status in JobStatus::ALL.iter().copied() {
            std::fs::create_dir_all(root.join(status.as_str()))?;
        }
        std::fs::create_dir_all(root.join("files"))?;
        std::fs::create_dir_all(root.join("outputs"))?;
        let store = Arc::new(Self {
            folders: Mutex::new(Folders { root: root.clone() }),
            root,
            tx: watch::channel(Listing::default()).0,
        });
        store.publish();
        Ok(store)
    }

    pub fn subscribe(&self) -> watch::Receiver<Listing> {
        self.tx.subscribe()
    }

    pub fn outputs_dir(&self, id: &JobId) -> PathBuf {
        self.root.join("outputs").join(id)
    }

    fn files_dir(&self, id: &JobId) -> PathBuf {
        self.root.join("files").join(id)
    }

    /// Which status folder `id` is in (it can move while nobody holds the lock, so this is only a snapshot).
    fn find(&self, id: &JobId) -> Option<(JobStatus, PathBuf)> {
        self.folders.lock().find(id)
    }

    fn read(&self, id: &JobId) -> StoreResult<(JobStatus, Job)> {
        self.folders.lock().read(id)
    }

    fn mutate<T>(
        &self,
        id: &JobId,
        f: impl FnOnce(JobStatus, &mut Job) -> StoreResult<T>,
    ) -> StoreResult<T> {
        let out = {
            // one read-modify-write of a job file at a time
            let folders = self.folders.lock();
            let (status, mut job) = folders.read(id)?;
            let out = f(status, &mut job)?;
            folders.write(folders.find(id).map_or(status, |(s, _)| s), id, &mut job)?;
            out
        };
        self.publish();
        Ok(out)
    }

    /* ---------- queries ---------- */

    fn summarize(id: &JobId, status: JobStatus, job: &Job) -> JobSummary {
        JobSummary {
            id: id.clone(),
            status,
            date_created: job.date_created,
            date_updated: job.date_updated,
            steps: job
                .steps
                .iter()
                .enumerate()
                .map(|(index, s)| StepSummary {
                    index,
                    status: s.status,
                    processors: s.args.settings.processors.clone(),
                    target_name: file_name(&s.args.target_path),
                    source_names: s.args.source_paths.iter().map(|p| file_name(p)).collect(),
                    output_path: s
                        .args
                        .output_path
                        .as_path()
                        .map(|p| p.to_string_lossy().into_owned()),
                    output: s.output.clone(),
                })
                .collect(),
        }
    }

    pub fn list(&self) -> Listing {
        self.folders.lock().list()
    }

    pub fn publish(&self) {
        self.tx.send_replace(self.list());
    }

    pub fn ids(&self, status: JobStatus) -> Vec<JobId> {
        let l = self.list();
        let list = match status {
            JobStatus::Drafted => l.drafted,
            JobStatus::Queued => l.queued,
            JobStatus::Completed => l.completed,
            JobStatus::Failed => l.failed,
        };
        list.into_iter().map(|j| j.id).collect()
    }

    /* ---------- commands ---------- */

    pub fn create(&self, id: &JobId) -> StoreResult {
        let folders = self.folders.lock();
        if folders.find(id).is_some() {
            return Err(StoreError::AlreadyExists(id.clone()));
        }
        let mut job = Job {
            version: Version::V1,
            date_created: now(),
            date_updated: None,
            steps: vec![],
        };
        folders.write(JobStatus::Drafted, id, &mut job)?;
        drop(folders);
        self.publish();
        Ok(())
    }

    pub fn add_step(&self, id: &JobId, args: StepArgs) -> StoreResult {
        self.mutate(id, |status, job| {
            if status != JobStatus::Drafted {
                return Err(StoreError::WrongState("only drafted jobs can be edited"));
            }
            job.steps.push(Step {
                args,
                status: StepStatus::Drafted,
                output: None,
            });
            Ok(())
        })
    }

    pub fn insert_step(&self, id: &JobId, index: usize, args: StepArgs) -> StoreResult {
        self.mutate(id, |status, job| {
            if status != JobStatus::Drafted {
                return Err(StoreError::WrongState("only drafted jobs can be edited"));
            }
            if index >= job.steps.len() {
                return Err(StoreError::NoSuchStep(index));
            }
            job.steps.insert(
                index,
                Step {
                    args,
                    status: StepStatus::Drafted,
                    output: None,
                },
            );
            Ok(())
        })
    }

    pub fn remove_step(&self, id: &JobId, index: usize) -> StoreResult {
        self.mutate(id, |status, job| {
            if status != JobStatus::Drafted {
                return Err(StoreError::WrongState("only drafted jobs can be edited"));
            }
            if index >= job.steps.len() {
                return Err(StoreError::NoSuchStep(index));
            }
            job.steps.remove(index);
            Ok(())
        })
    }

    /// Where step `index` of `id` will put its result (extension follows its target).
    pub fn step_output_path(&self, id: &JobId, index: usize, ext: &str) -> PathBuf {
        self.outputs_dir(id).join(format!("{index}.{ext}"))
    }

    /// `remix_step`: a new step whose target is the output of an earlier step.
    pub fn remix_step(&self, id: &JobId, index: usize, mut args: StepArgs) -> StoreResult {
        let (_, job) = self.read(id)?;
        let step = job.steps.get(index).ok_or(StoreError::NoSuchStep(index))?;
        // the step wrote its result as its target, or as the format it asked for
        let ext = Media::of(&step.args.target_path)
            .written_as(step.args.settings.output.format)
            .extension();
        args.target_path = self.step_output_path(id, index, ext);
        self.add_step(id, args)
    }

    pub fn submit(&self, id: &JobId) -> StoreResult {
        let folders = self.folders.lock();
        let (status, mut job) = folders.read(id)?;
        if status != JobStatus::Drafted || job.steps.is_empty() {
            return Err(StoreError::WrongState(
                "only a drafted job with at least one step can be submitted",
            ));
        }
        job.steps
            .iter_mut()
            .for_each(|s| s.status = StepStatus::Queued);
        folders.write(JobStatus::Drafted, id, &mut job)?;
        folders.move_to(id, JobStatus::Drafted, JobStatus::Queued)?;
        drop(folders);
        self.publish();
        Ok(())
    }

    pub fn delete(&self, id: &JobId) -> StoreResult {
        let folders = self.folders.lock();
        let (_, path) = folders
            .find(id)
            .ok_or_else(|| StoreError::NotFound(id.clone()))?;
        std::fs::remove_file(path)?;
        let _ = std::fs::remove_dir_all(self.files_dir(id));
        let _ = std::fs::remove_dir_all(self.outputs_dir(id));
        drop(folders);
        self.publish();
        Ok(())
    }

    /// `retry_job`: a failed job goes back to the queue with every step queued again.
    pub fn retry(&self, id: &JobId) -> StoreResult {
        let folders = self.folders.lock();
        let (status, mut job) = folders.read(id)?;
        if status != JobStatus::Failed {
            return Err(StoreError::WrongState("only failed jobs can be retried"));
        }
        job.steps.iter_mut().for_each(|s| {
            s.status = StepStatus::Queued;
            s.output = None;
        });
        folders.write(JobStatus::Failed, id, &mut job)?;
        folders.move_to(id, JobStatus::Failed, JobStatus::Queued)?;
        drop(folders);
        self.publish();
        Ok(())
    }

    /// Link (or copy) an input into the job's own folder so it outlives the upload.
    pub fn adopt_file(&self, id: &JobId, from: &Path, label: &str) -> Result<PathBuf> {
        let dir = self.files_dir(id);
        std::fs::create_dir_all(&dir)?;
        let name = format!(
            "{}-{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)?
                .as_nanos(),
            label.replace('/', "_")
        );
        let to = dir.join(name);
        if std::fs::hard_link(from, &to).is_err() {
            std::fs::copy(from, &to)?;
        }
        Ok(to)
    }

    /// Settings needed by every step of a job, so models can be prepared before it starts.
    pub fn required_units(&self, id: &JobId) -> Result<Vec<UnitId>> {
        let (_, job) = self.read(id)?;
        let mut units: Vec<UnitId> = job
            .steps
            .iter()
            .flat_map(|s| s.args.settings.job_units())
            .collect();
        units.sort();
        units.dedup();
        Ok(units)
    }

    pub fn is_queued(&self, id: &JobId) -> bool {
        self.find(id).is_some_and(|(s, _)| s == JobStatus::Queued)
    }

    /* ---------- running ---------- */

    pub fn run(&self, app: &Arc<AppState>, id: &JobId, control: Control) -> Result<()> {
        let (status, job) = self.read(id)?;
        if status != JobStatus::Queued {
            return Err(StoreError::WrongState("only queued jobs can run").into());
        }
        let total = job.steps.len();
        let outcome = (|| -> Result<()> {
            for index in 0..total {
                self.mutate(id, |_, j| {
                    j.steps[index].status = StepStatus::Started;
                    Ok(())
                })?;
                let args = &self.read(id)?.1.steps[index].args;
                let result = control.remap(
                    |p, m| {
                        (
                            (index as f32 + p) / total as f32,
                            format!("step {}/{total} · {m}", index + 1),
                        )
                    },
                    |part| self.run_step(app, id, index, args, part),
                );
                match result {
                    Ok(output) => self.mutate(id, |_, j| {
                        j.steps[index].status = StepStatus::Completed;
                        j.steps[index].output = Some(output);
                        Ok(())
                    })?,
                    Err(e) => {
                        let _ = self.mutate(id, |_, j| {
                            j.steps[index].status = StepStatus::Failed;
                            Ok(())
                        });
                        return Err(e.context(format!("step {} failed", index + 1)));
                    }
                }
            }
            self.finalize(id)
        })();
        let folders = self.folders.lock();
        let result = match &outcome {
            Ok(()) => folders.move_to(id, JobStatus::Queued, JobStatus::Completed),
            Err(_) => folders.move_to(id, JobStatus::Queued, JobStatus::Failed),
        };
        drop(folders);
        self.publish();
        result?;
        outcome
    }

    fn run_step(
        &self,
        app: &Arc<AppState>,
        id: &JobId,
        index: usize,
        args: &StepArgs,
        control: Control,
    ) -> Result<FileName> {
        let target = resolve_existing(&args.target_path)?;
        let run_id: FileName = format!("job-{id}-{index}")
            .parse()
            .context("the step's run name")?;
        let request = pipeline::RunRequest {
            settings: &args.settings,
            sources: &args.source_paths,
            target: &target,
            media: Media::of(&target).written_as(args.settings.output.format),
            run_id: &run_id,
        };
        let out_id = pipeline::run(&app.work, &request, control)?;
        let ext = out_id.extension().unwrap_or("png").to_string();
        let dir = self.outputs_dir(id);
        std::fs::create_dir_all(&dir)?;
        let name: FileName = format!("{index}.{ext}")
            .parse()
            .context("the step's output name")?;
        let from = app.work.outputs_dir().join(&out_id);
        let to = dir.join(&name);
        crate::fsutil::move_file(&from, &to)?;
        Ok(name)
    }

    /// `finalize_steps`: steps that share an `output_path` are joined (videos) or the last one wins (images);
    /// a directory receives every step output.
    fn finalize(&self, id: &JobId) -> Result<()> {
        let (_, job) = self.read(id)?;
        let mut groups: Vec<(&Path, Vec<PathBuf>)> = Vec::new();
        for step in &job.steps {
            let (Some(out), Some(file)) = (step.args.output_path.as_path(), &step.output) else {
                continue;
            };
            let path = self.outputs_dir(id).join(file);
            // Compared as written: `Path` equality would treat `out/` and `out` as the same place.
            match groups
                .iter_mut()
                .find(|(o, _)| o.as_os_str() == out.as_os_str())
            {
                Some((_, v)) => v.push(path),
                None => groups.push((out, vec![path])),
            }
        }
        for (out, paths) in groups {
            if out.is_dir() || out.as_os_str().as_encoded_bytes().ends_with(b"/") {
                std::fs::create_dir_all(out)?;
                for p in &paths {
                    let name = p
                        .file_name()
                        .map(|n| n.to_string_lossy().into_owned())
                        .unwrap_or_default();
                    std::fs::copy(p, out.join(format!("{id}-{name}")))?;
                }
                continue;
            }
            if let Some(parent) = out.parent().filter(|p| !p.as_os_str().is_empty()) {
                std::fs::create_dir_all(parent)?;
            }
            let all_videos = paths.iter().all(|p| Media::of(p).is_video());
            if all_videos && paths.len() > 1 {
                concat_videos(&paths, out)?;
            } else if let Some(last) = paths.last() {
                std::fs::copy(last, out)?;
            }
        }
        Ok(())
    }
}

/// A remixed step points at a file that only exists once the earlier step ran; its extension can change
/// (e.g. a background-removed image becomes a PNG), so fall back to whatever `<index>.*` exists.
fn resolve_existing(path: &Path) -> Result<PathBuf> {
    if path.is_file() {
        return Ok(path.to_path_buf());
    }
    if let (Some(dir), Some(stem)) = (path.parent(), path.file_stem())
        && let Ok(entries) = std::fs::read_dir(dir)
    {
        for e in entries.flatten() {
            if e.path().file_stem() == Some(stem) && e.path().is_file() {
                return Ok(e.path());
            }
        }
    }
    bail!("the target {} does not exist", path.display())
}

/// `concat_video`: join with the concat demuxer, no re-encode.
pub fn concat_videos(paths: &[PathBuf], out: &Path) -> Result<()> {
    use std::fmt::Write as _;
    let list = out.with_extension("concat.txt");
    let mut body = String::new();
    for p in paths {
        let full = std::fs::canonicalize(p).unwrap_or_else(|_| p.clone());
        let _ = writeln!(
            body,
            "file '{}'",
            full.display().to_string().replace('\'', "'\\''")
        );
    }
    std::fs::write(&list, body)?;
    let joined = Args::quiet()
        .arg("-y")
        .flag("-f", "concat")
        .flag("-safe", "0")
        .input(&list)
        .flag("-c", "copy")
        .output(out)
        .run();
    let _ = std::fs::remove_file(&list);
    let joined = joined?;
    if !joined.status.success() {
        bail!(
            "joining the step videos failed: {}",
            String::from_utf8_lossy(&joined.stderr).trim()
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn id(s: &str) -> JobId {
        s.parse().unwrap()
    }

    fn args(target: &str) -> StepArgs {
        StepArgs {
            settings: Settings::default(),
            source_paths: vec!["/tmp/a.jpg".into()],
            target_path: target.into(),
            output_path: PathBufOrEmpty::default(),
        }
    }

    #[test]
    fn a_job_file_written_by_python_is_read() {
        // `datetime.now().astimezone().isoformat()`: microseconds and an offset
        let json = r#"{"version": "1", "date_created": "2026-11-28T10:00:00.123456+01:00", "date_updated": null, "steps": []}"#;
        let job: Job = serde_json::from_str(json).unwrap();
        assert_eq!(job.version, Version::V1);
        assert_eq!(
            job.date_created.to_rfc3339(),
            "2026-11-28T10:00:00.123456+01:00"
        );
        assert!(job.date_updated.is_none());
        assert!(
            serde_json::from_str::<Job>(&json.replace("\"1\"", "\"2\"")).is_err(),
            "another layout is refused"
        );
    }

    #[test]
    fn a_blank_output_path_is_no_output_path() {
        let step = |output: &str| -> StepArgs {
            let mut json = serde_json::to_value(args("/tmp/t.jpg")).unwrap();
            json["output_path"] = serde_json::from_str(output).unwrap();
            serde_json::from_value(json).unwrap()
        };
        assert_eq!(step("\"\"").output_path.as_path(), None);
        assert_eq!(step("null").output_path.as_path(), None);
        assert_eq!(
            step("\"out/\"").output_path.as_path().unwrap().as_os_str(),
            "out/",
            "a trailing slash survives: it means a directory"
        );
    }

    #[test]
    fn lifecycle_follows_the_status_folders() {
        let dir = tempfile::tempdir().unwrap();
        let store = JobStore::new(dir.path().to_path_buf()).unwrap();
        store.create(&id("one")).unwrap();
        assert!(
            store.create(&id("one")).is_err(),
            "duplicate ids are refused"
        );
        assert!(
            store.submit(&id("one")).is_err(),
            "cannot submit an empty job"
        );

        store.add_step(&id("one"), args("/tmp/t.mp4")).unwrap();
        store.add_step(&id("one"), args("/tmp/t2.png")).unwrap();
        store
            .insert_step(&id("one"), 0, args("/tmp/first.png"))
            .unwrap();
        store.remove_step(&id("one"), 1).unwrap();
        assert_eq!(store.list().drafted[0].steps.len(), 2);

        store.submit(&id("one")).unwrap();
        let l = store.list();
        assert!(l.drafted.is_empty() && l.queued.len() == 1);
        assert!(
            l.queued[0]
                .steps
                .iter()
                .all(|s| s.status == StepStatus::Queued)
        );
        assert!(
            store.add_step(&id("one"), args("/tmp/x.png")).is_err(),
            "queued jobs are frozen"
        );

        store.delete(&id("one")).unwrap();
        assert!(store.list().queued.is_empty());
    }

    #[test]
    fn remix_points_at_the_previous_output_and_retry_requeues() {
        let dir = tempfile::tempdir().unwrap();
        let store = JobStore::new(dir.path().to_path_buf()).unwrap();
        store.create(&id("j")).unwrap();
        store.add_step(&id("j"), args("/tmp/clip.mp4")).unwrap();
        store.remix_step(&id("j"), 0, args("ignored")).unwrap();
        let steps = &store.list().drafted[0].steps;
        assert_eq!(steps[1].target_name, "0.mp4");

        store.submit(&id("j")).unwrap();
        // simulate a failure, then retry
        store
            .folders
            .lock()
            .move_to(&id("j"), JobStatus::Queued, JobStatus::Failed)
            .unwrap();
        assert!(store.retry(&id("j")).is_ok());
        assert_eq!(store.list().queued.len(), 1);
        assert!(store.retry(&id("j")).is_err());
    }

    #[test]
    fn job_files_round_trip_args() {
        let a = args("/tmp/t.png");
        let json = serde_json::to_value(&a).unwrap();
        // settings are flattened next to the paths, like facefusion's step args
        assert!(
            json.get("processors").is_some()
                && json.get("target_path").is_some()
                && json.get("source_paths").is_some()
        );
        let back: StepArgs = serde_json::from_value(json).unwrap();
        assert_eq!(
            back.settings.face_swapper.model,
            a.settings.face_swapper.model
        );
    }

    #[test]
    fn adopted_file_names_are_shown_without_the_prefix() {
        assert_eq!(
            file_name(Path::new(
                "/x/.jobs/files/j/1795923282749184000-target-240p.mp4"
            )),
            "target-240p.mp4"
        );
        assert_eq!(file_name(Path::new("/x/clip-final.mp4")), "clip-final.mp4");
        assert_eq!(file_name(Path::new("2024-report.png")), "2024-report.png");
    }

    #[test]
    fn remixed_targets_resolve_across_extensions() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("0.png"), b"x").unwrap();
        assert_eq!(
            resolve_existing(&dir.path().join("0.jpg")).unwrap(),
            dir.path().join("0.png")
        );
        assert!(resolve_existing(&dir.path().join("9.jpg")).is_err());
    }
}
