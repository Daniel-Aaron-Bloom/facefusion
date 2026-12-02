//! Client-assigned upload ids let the UI show a picked file instantly (from a local blob URL)
//! and queue a run before the bytes have even reached the server.
//!
//! Every id has a slot that starts out pending and is settled once, by the upload finishing or failing. Anything may
//! wait on an id at any time, before or after its bytes have arrived: there is nothing to declare first.

use crate::{client_id::ClientId, error::UploadFailed};
use parking_lot::Mutex;
use std::{
    collections::{HashMap, VecDeque},
    path::PathBuf,
    sync::Arc,
};
use tokio::sync::watch;

/// How many uploads are remembered; when more arrive the oldest settled ones are forgotten (and their files removed).
const REMEMBERED: usize = 1024;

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

#[derive(Default)]
struct Slots {
    by_id: HashMap<ClientId, Arc<watch::Sender<State>>>,
    /// Ids, oldest first.
    order: VecDeque<ClientId>,
}

pub struct Uploads {
    pub dir: PathBuf,
    slots: Mutex<Slots>,
}

impl Uploads {
    /// Files a previous run of the server left in `dir` are removed: nothing remembers their ids any more, and the UI
    /// sends its files again when it notices the restart.
    pub fn new(dir: PathBuf) -> std::io::Result<Self> {
        std::fs::create_dir_all(&dir)?;
        for entry in std::fs::read_dir(&dir)?.flatten() {
            if entry.file_type().is_ok_and(|t| t.is_file()) {
                let _ = std::fs::remove_file(entry.path());
            }
        }
        Ok(Self {
            dir,
            slots: Mutex::default(),
        })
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
        }
        slot
    }

    pub fn complete(&self, id: &ClientId, path: PathBuf, name: String) {
        self.slot(id)
            .send_replace(State::Done(Uploaded { path, name }));
    }

    pub fn fail(&self, id: &ClientId, error: String) {
        self.slot(id).send_replace(State::Failed(error));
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
