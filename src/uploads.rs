//! Client-assigned upload ids let the UI show a picked file instantly (from a local blob URL)
//! and queue a run before the bytes have even reached the server.
//!
//! Every id has a slot that starts out pending and is settled once, by the upload finishing or failing. Anything may
//! wait on an id at any time, before or after its bytes have arrived: there is nothing to declare first.
//!
//! Uploads live as long as the server, with one exception. A page that is about to reload (it was told a different
//! build is serving) has its uploads *kept* under a recovery id: a note beside each file lets the next server bring
//! it back, so the reloaded page can ask for them by that id instead of having them picked again. Kept uploads expire
//! [`KEEP_FOR`] after they were last kept or recovered; everything else is removed when the server starts.

use crate::{client_id::ClientId, error::UploadFailed};
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use std::{
    collections::{HashMap, HashSet, VecDeque},
    io,
    path::{Path, PathBuf},
    sync::Arc,
    time::{Duration, SystemTime, UNIX_EPOCH},
};
use tokio::sync::watch;

/// How many uploads are remembered; when more arrive the oldest settled ones are forgotten (and their files removed).
const REMEMBERED: usize = 1024;

/// How long a kept upload survives server restarts after it was last kept or recovered.
const KEEP_FOR: Duration = Duration::from_hours(24);

/// The note beside a kept upload is `<id>.kept.json` (an upload's own file is `<id>.<letters and digits>`).
const NOTE_SUFFIX: &str = ".kept.json";

/// An upload that arrived.
#[derive(Clone, Debug)]
pub struct Uploaded {
    pub path: PathBuf,
    /// The file name the user picked.
    pub name: String,
}

#[derive(Clone, Debug)]
enum State {
    Pending,
    Done(Uploaded),
    Failed(String),
}

/// What is written beside a kept upload, so that the next server knows it.
#[derive(Serialize, Deserialize)]
struct Note {
    recovery: ClientId,
    /// The file name the user picked.
    name: String,
    /// The upload's file, in the same folder.
    file: String,
    /// When it was last kept or recovered, in seconds since the Unix epoch.
    kept_at: u64,
}

#[derive(Default)]
struct Slots {
    by_id: HashMap<ClientId, Arc<watch::Sender<State>>>,
    /// Ids, oldest first.
    order: VecDeque<ClientId>,
    /// The kept uploads and the recovery id each is kept under.
    kept: HashMap<ClientId, ClientId>,
}

pub struct Uploads {
    pub dir: PathBuf,
    slots: Mutex<Slots>,
}

fn unix_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}

impl Uploads {
    /// Kept uploads a previous run of the server left in `dir` are brought back (unless they expired); every other
    /// file there is removed: nothing remembers its id any more, and the UI sends its files again when it notices the
    /// restart.
    pub fn new(dir: PathBuf) -> io::Result<Self> {
        std::fs::create_dir_all(&dir)?;
        let uploads = Self {
            dir,
            slots: Mutex::default(),
        };
        uploads.recover_kept()?;
        Ok(uploads)
    }

    fn recover_kept(&self) -> io::Result<()> {
        let files: Vec<PathBuf> = std::fs::read_dir(&self.dir)?
            .flatten()
            .filter(|entry| entry.file_type().is_ok_and(|t| t.is_file()))
            .map(|entry| entry.path())
            .collect();
        let now = unix_now();
        let mut keep = HashSet::new();
        let mut slots = self.slots.lock();
        for note_path in &files {
            let Some((id, note)) = read_note(note_path) else {
                continue;
            };
            let path = self.dir.join(&note.file);
            // a clock that went backwards counts as fresh
            let fresh = now.saturating_sub(note.kept_at) < KEEP_FOR.as_secs();
            if !fresh || !path.is_file() {
                continue;
            }
            keep.insert(note_path.clone());
            keep.insert(path.clone());
            let upload = Uploaded {
                path,
                name: note.name,
            };
            slots
                .by_id
                .insert(id.clone(), Arc::new(watch::channel(State::Done(upload)).0));
            slots.order.push_back(id.clone());
            slots.kept.insert(id, note.recovery);
        }
        drop(slots);
        for file in files.into_iter().filter(|f| !keep.contains(f)) {
            let _ = std::fs::remove_file(file);
        }
        Ok(())
    }

    fn note_path(&self, id: &ClientId) -> PathBuf {
        self.dir.join(format!("{id}{NOTE_SUFFIX}"))
    }

    /// The slot of `id`, made pending the first time anyone mentions it.
    fn slot(&self, id: &ClientId) -> Arc<watch::Sender<State>> {
        let mut slots = self.slots.lock();
        if let Some(slot) = slots.by_id.get(id) {
            return slot.clone();
        }
        let slot = Arc::new(watch::channel(State::Pending).0);
        slots.by_id.insert(id.clone(), slot.clone());
        slots.order.push_back(id.clone());
        // forget the oldest that are settled; a pending one is still being waited for
        let mut index = 0;
        while slots.order.len() > REMEMBERED && index < slots.order.len() {
            let old = slots.order[index].clone();
            let settled = slots
                .by_id
                .get(&old)
                .is_some_and(|s| !matches!(*s.borrow(), State::Pending));
            if !settled {
                index += 1;
                continue;
            }
            slots.order.remove(index);
            if let Some(State::Done(upload)) = slots.by_id.remove(&old).map(|s| s.borrow().clone())
            {
                let _ = std::fs::remove_file(upload.path);
            }
            if slots.kept.remove(&old).is_some() {
                let _ = std::fs::remove_file(self.note_path(&old));
            }
        }
        slot
    }

    pub fn complete(&self, id: &ClientId, path: PathBuf, name: String) {
        self.slot(id)
            .send_replace(State::Done(Uploaded { path, name }));
    }

    pub fn fail(&self, id: &ClientId, error: String) {
        self.slot(id).send_replace(State::Failed(error));
        if self.slots.lock().kept.remove(id).is_some() {
            let _ = std::fs::remove_file(self.note_path(id));
        }
    }

    /// The upload if it has arrived; unlike [`Uploads::wait`] this never waits, and an unknown id stays unknown.
    pub fn get(&self, id: &ClientId) -> Option<Uploaded> {
        let slots = self.slots.lock();
        match &*slots.by_id.get(id)?.borrow() {
            State::Done(upload) => Some(upload.clone()),
            _ => None,
        }
    }

    /// Keep an upload that has arrived through server restarts, under `recovery` (see the module docs).
    pub fn keep(&self, id: &ClientId, recovery: &ClientId) -> io::Result<()> {
        let upload = self
            .get(id)
            .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, "no such upload"))?;
        self.write_note(id, recovery, &upload)?;
        self.slots.lock().kept.insert(id.clone(), recovery.clone());
        Ok(())
    }

    /// Keep every upload in `ids` that has arrived (see [`Uploads::keep`]); the ones that were kept.
    pub fn keep_all(&self, ids: &[ClientId], recovery: &ClientId) -> Vec<ClientId> {
        ids.iter()
            .filter(|id| match self.keep(id, recovery) {
                Ok(()) => true,
                Err(error) if error.kind() == io::ErrorKind::NotFound => false,
                Err(error) => {
                    tracing::warn!("cannot keep upload {id}: {error}");
                    false
                }
            })
            .cloned()
            .collect()
    }

    /// The uploads kept under `recovery` that are still here. Each is kept for another [`KEEP_FOR`].
    pub fn recover(&self, recovery: &ClientId) -> Vec<ClientId> {
        let found: Vec<(ClientId, Uploaded)> = {
            let slots = self.slots.lock();
            slots
                .kept
                .iter()
                .filter(|(_, kept_under)| *kept_under == recovery)
                .filter_map(|(id, _)| match &*slots.by_id.get(id)?.borrow() {
                    State::Done(upload) => Some((id.clone(), upload.clone())),
                    _ => None,
                })
                .collect()
        };
        for (id, upload) in &found {
            if let Err(error) = self.write_note(id, recovery, upload) {
                tracing::warn!("cannot keep upload {id} for longer: {error}");
            }
        }
        found.into_iter().map(|(id, _)| id).collect()
    }

    fn write_note(&self, id: &ClientId, recovery: &ClientId, upload: &Uploaded) -> io::Result<()> {
        let file = upload
            .path
            .file_name()
            .and_then(|f| f.to_str())
            .ok_or_else(|| io::Error::other("an upload without a file name"))?;
        let note = Note {
            recovery: recovery.clone(),
            name: upload.name.clone(),
            file: file.to_string(),
            kept_at: unix_now(),
        };
        std::fs::write(self.note_path(id), serde_json::to_vec(&note)?)
    }

    /// The upload once it has arrived (or the reason it never will).
    pub async fn wait(&self, id: &ClientId) -> Result<Uploaded, UploadFailed> {
        let mut state = self.slot(id).subscribe();
        loop {
            match &*state.borrow_and_update() {
                State::Done(upload) => return Ok(upload.clone()),
                State::Failed(error) => return Err(UploadFailed(error.clone())),
                State::Pending => {}
            }
            state
                .changed()
                .await
                .map_err(|_| UploadFailed("the upload was forgotten".into()))?;
        }
    }
}

/// A note and the id it is about, if `path` is one (and a sound one: its file must be a plain name in the same folder).
fn read_note(path: &Path) -> Option<(ClientId, Note)> {
    let id = path
        .file_name()?
        .to_str()?
        .strip_suffix(NOTE_SUFFIX)?
        .parse()
        .ok()?;
    let note: Note = serde_json::from_slice(&std::fs::read(path).ok()?).ok()?;
    let plain = Path::new(&note.file).file_name().and_then(|f| f.to_str()) == Some(&note.file);
    plain.then_some((id, note))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    fn id(text: &str) -> ClientId {
        text.parse().unwrap()
    }

    fn uploads() -> Uploads {
        Uploads::new(tempfile::tempdir().unwrap().keep()).unwrap()
    }

    #[tokio::test]
    async fn waiting_before_the_upload_arrives_resolves_when_it_does() {
        let uploads = Arc::new(uploads());
        let waiter = tokio::spawn({
            let uploads = uploads.clone();
            async move { uploads.wait(&id("a")).await }
        });
        tokio::time::sleep(Duration::from_millis(20)).await;
        assert!(!waiter.is_finished());
        uploads.complete(&id("a"), "/x/a.png".into(), "face.png".into());
        let got = waiter.await.unwrap().unwrap();
        assert_eq!(
            (got.path, got.name),
            ("/x/a.png".into(), "face.png".to_string())
        );
    }

    #[tokio::test]
    async fn waiting_after_the_upload_arrived_returns_at_once() {
        let uploads = uploads();
        uploads.complete(&id("a"), "/x/a.png".into(), "a.png".into());
        assert_eq!(uploads.wait(&id("a")).await.unwrap().name, "a.png");
        uploads.fail(&id("b"), "disk full".into());
        assert_eq!(
            uploads.wait(&id("b")).await.unwrap_err().to_string(),
            "disk full"
        );
    }

    #[tokio::test]
    async fn an_upload_does_not_wake_those_waiting_for_another() {
        let uploads = Arc::new(uploads());
        let other = tokio::spawn({
            let uploads = uploads.clone();
            async move { uploads.wait(&id("other")).await }
        });
        uploads.complete(&id("a"), "/x/a".into(), "a".into());
        tokio::time::sleep(Duration::from_millis(20)).await;
        assert!(!other.is_finished());
        other.abort();
    }

    #[test]
    fn files_left_by_an_earlier_server_are_removed() {
        let dir = tempfile::tempdir().unwrap().keep();
        std::fs::write(dir.join("old.png"), b"x").unwrap();
        let uploads = Uploads::new(dir.clone()).unwrap();
        assert_eq!(std::fs::read_dir(&uploads.dir).unwrap().count(), 0);
    }

    /// An upload as `put_upload` stores it.
    fn arrive(uploads: &Uploads, name: &str) -> PathBuf {
        let path = uploads.dir.join(format!("{name}.png"));
        std::fs::write(&path, b"x").unwrap();
        uploads.complete(&id(name), path.clone(), format!("{name}.png"));
        path
    }

    #[test]
    fn kept_uploads_come_back_after_a_restart_and_the_rest_do_not() {
        let uploads = uploads();
        let kept = arrive(&uploads, "kept");
        let plain = arrive(&uploads, "plain");
        uploads.keep(&id("kept"), &id("tab")).unwrap();
        assert!(uploads.keep(&id("never-sent"), &id("tab")).is_err());

        let again = Uploads::new(uploads.dir.clone()).unwrap();
        let back = again.get(&id("kept")).unwrap();
        assert_eq!((back.path, back.name.as_str()), (kept, "kept.png"));
        assert!(again.get(&id("plain")).is_none() && !plain.exists());
        assert_eq!(again.recover(&id("tab")), vec![id("kept")]);
        assert_eq!(again.recover(&id("another-tab")), vec![]);
    }

    #[test]
    fn uploads_that_arrived_can_be_kept_afterwards() {
        let uploads = uploads();
        arrive(&uploads, "a");
        let kept = uploads.keep_all(&[id("a"), id("not-here")], &id("tab"));
        assert_eq!(kept, vec![id("a")]);
        let again = Uploads::new(uploads.dir.clone()).unwrap();
        assert_eq!(again.recover(&id("tab")), vec![id("a")]);
    }

    #[test]
    fn kept_uploads_expire() {
        let uploads = uploads();
        let file = arrive(&uploads, "old");
        uploads.keep(&id("old"), &id("tab")).unwrap();
        let note_path = uploads.note_path(&id("old"));
        let mut note: Note = serde_json::from_slice(&std::fs::read(&note_path).unwrap()).unwrap();
        note.kept_at -= KEEP_FOR.as_secs() + 1;
        std::fs::write(&note_path, serde_json::to_vec(&note).unwrap()).unwrap();

        let again = Uploads::new(uploads.dir.clone()).unwrap();
        assert!(again.get(&id("old")).is_none());
        assert!(!file.exists() && !note_path.exists());
    }

    #[test]
    fn a_note_cannot_point_outside_the_uploads_folder() {
        let uploads = uploads();
        let outside = tempfile::tempdir().unwrap();
        std::fs::write(outside.path().join("secret.txt"), b"x").unwrap();
        let note = Note {
            recovery: id("tab"),
            name: "secret.txt".into(),
            file: format!(
                "../{}/secret.txt",
                outside.path().file_name().unwrap().to_str().unwrap()
            ),
            kept_at: unix_now(),
        };
        std::fs::write(
            uploads.note_path(&id("evil")),
            serde_json::to_vec(&note).unwrap(),
        )
        .unwrap();
        let again = Uploads::new(uploads.dir.clone()).unwrap();
        assert!(again.get(&id("evil")).is_none());
        assert!(outside.path().join("secret.txt").exists());
    }

    #[test]
    fn the_oldest_settled_uploads_are_forgotten_and_their_files_removed() {
        let uploads = uploads();
        let first = uploads.dir.join("first.bin");
        std::fs::write(&first, b"x").unwrap();
        uploads.complete(&id("first"), first.clone(), "first.bin".into());
        for n in 0..REMEMBERED {
            uploads.complete(
                &id(&format!("u{n}")),
                uploads.dir.join(format!("u{n}.bin")),
                "x".into(),
            );
        }
        assert!(!first.exists());
        assert_eq!(uploads.slots.lock().by_id.len(), REMEMBERED);
    }
}
