//! What the video pipeline's threads share: the signal that stops them all, and the face tracker's look-ahead.

use crate::{error::CancellationToken, faces::Face};
use crossbeam_channel::{Receiver, Sender, bounded, unbounded};
use parking_lot::Mutex;
use std::{collections::BTreeMap, sync::Arc};

/// Stops every thread of one run, whether the user cancelled or a worker failed first.
pub(super) struct Abort {
    /// Seen by the processors, which stop between faces.
    pub token: CancellationToken,
    /// Dropping the sender makes `signal` ready for every receiver at once; that is how threads blocked on a channel
    /// wake up (a token can only be polled).
    gate: Mutex<Option<Sender<()>>>,
    pub signal: Receiver<()>,
}

impl Abort {
    /// Cancelling `user` aborts the run as well, as soon as [`Abort::trigger`] is called by whoever notices.
    pub fn new(user: &CancellationToken) -> Self {
        let (gate, signal) = bounded(0);
        Self {
            token: user.child_token(),
            gate: Mutex::new(Some(gate)),
            signal,
        }
    }

    pub fn trigger(&self) {
        self.token.cancel();
        self.gate.lock().take();
    }

    pub fn is_set(&self) -> bool {
        self.token.is_cancelled()
    }
}

/// Detections of the frames around the one being rendered, for the face tracker. Frames are detected as they arrive (in
/// any order, by any worker); a frame is released for rendering, strictly in order, once the `radius` frames after it
/// have been detected too. Released frames come out of the channel [`Window::new`] returns, which closes after the last
/// one. Frames outside the video simply have no faces (black frames are used there).
pub(super) struct Window {
    radius: u64,
    state: Mutex<WindowState>,
}

struct WindowState {
    /// How many frames will exist (the reader shortens this when the video ends early).
    total: u64,
    next: u64,
    detected: BTreeMap<u64, Arc<[Face]>>,
    waiting: BTreeMap<u64, Vec<u8>>,
    /// `None` once everything has been released, which closes the channel.
    released: Option<Sender<Ready>>,
}

pub(super) struct Ready {
    pub index: u64,
    pub bytes: Vec<u8>,
    /// Detections of frames `index - radius ..= index + radius`.
    pub frames: Vec<Arc<[Face]>>,
}

impl Window {
    pub fn new(radius: u64, total: u64) -> (Self, Receiver<Ready>) {
        let (released, ready) = unbounded();
        let state = WindowState {
            total,
            next: 0,
            detected: BTreeMap::new(),
            waiting: BTreeMap::new(),
            released: Some(released),
        };
        let window = Self {
            radius,
            state: Mutex::new(state),
        };
        window.release(&mut window.state.lock()); // an empty video closes the channel at once
        (window, ready)
    }

    pub fn insert(&self, index: u64, bytes: Vec<u8>, faces: Vec<Face>) {
        let mut st = self.state.lock();
        st.detected.insert(index, faces.into());
        st.waiting.insert(index, bytes);
        self.release(&mut st);
    }

    pub fn set_total(&self, total: u64) {
        let mut st = self.state.lock();
        st.total = st.total.min(total);
        self.release(&mut st);
    }

    /// Send every frame that can go now, and close the channel when none are left.
    fn release(&self, st: &mut WindowState) {
        while let Some(ready) = self.next_ready(st) {
            if let Some(released) = &st.released {
                let _ = released.send(ready);
            }
        }
        if st.next >= st.total {
            st.released = None;
        }
    }

    fn next_ready(&self, st: &mut WindowState) -> Option<Ready> {
        let n = st.next;
        if n >= st.total || !st.waiting.contains_key(&n) {
            return None;
        }
        let last_needed = (n + self.radius).min(st.total - 1);
        if !(n + 1..=last_needed).all(|j| st.detected.contains_key(&j)) {
            return None;
        }
        let bytes = st.waiting.remove(&n)?;
        let none: Arc<[Face]> = Arc::from([]);
        let frames = (0..=2 * self.radius)
            .map(|k| {
                (n + k)
                    .checked_sub(self.radius)
                    .and_then(|j| st.detected.get(&j))
                    .cloned()
                    .unwrap_or_else(|| none.clone())
            })
            .collect();
        st.next += 1;
        let keep_from = st.next.saturating_sub(self.radius);
        st.detected = st.detected.split_off(&keep_from);
        Some(Ready {
            index: n,
            bytes,
            frames,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crossbeam_channel::select;
    use std::time::Duration;

    fn fake_face() -> Face {
        Face {
            bbox: crate::faces::BBox::new(0.0, 0.0, 0.0, 0.0),
            detector_score: 1.0,
            lm5: [[0.0; 2]; 5],
            lm5_68: [[0.0; 2]; 5],
            lm68: [[0.0; 2]; 68],
            embedding: [].into(),
            embedding_norm: [].into(),
            gender: None,
            age: None,
            race: None,
        }
    }

    #[test]
    fn window_releases_frames_in_order_after_the_lookahead_is_detected() {
        let (w, ready) = Window::new(2, 5);
        let frame = |i: u64| vec![i as u8];
        // frames arrive out of order
        w.insert(1, frame(1), vec![fake_face()]);
        assert!(ready.try_recv().is_err(), "frame 0 has not arrived");
        w.insert(0, frame(0), vec![]);
        assert!(
            ready.try_recv().is_err(),
            "frame 0 needs frames 1 and 2 detected"
        );
        w.insert(2, frame(2), vec![fake_face(), fake_face()]);
        let r = ready.try_recv().expect("frame 0 is ready");
        assert_eq!((r.index, r.bytes), (0, vec![0]));
        // window of five: two missing frames before the start, frame 0, then frames 1 and 2
        assert_eq!(
            r.frames.iter().map(|f| f.len()).collect::<Vec<_>>(),
            [0, 0, 0, 1, 2]
        );
        assert!(ready.try_recv().is_err(), "frame 1 needs frame 3");
        w.insert(4, frame(4), vec![]);
        w.insert(3, frame(3), vec![]);
        // detecting frame 3 releases frames 1 and 2 at once, and 4 needs nothing after it
        for expected in 1..5 {
            assert_eq!(ready.try_recv().unwrap().index, expected);
        }
        assert!(ready.try_recv().is_err());
        assert!(
            ready.recv().is_err(),
            "the channel closes after the last frame"
        );
    }

    #[test]
    fn window_end_of_video_does_not_wait_for_frames_that_do_not_exist() {
        let (w, ready) = Window::new(3, 3);
        for i in 0..3 {
            w.insert(i, vec![], vec![]);
        }
        let first = ready.try_recv().unwrap();
        assert_eq!(first.frames.len(), 7);
        assert_eq!(
            (
                ready.try_recv().unwrap().index,
                ready.try_recv().unwrap().index
            ),
            (1, 2)
        );
        assert!(ready.recv().is_err());
        // a video that ends early shortens the plan
        let (w, ready) = Window::new(1, 10);
        w.insert(0, vec![], vec![]);
        w.insert(1, vec![], vec![]);
        assert_eq!(ready.try_recv().unwrap().index, 0);
        assert!(ready.try_recv().is_err(), "frame 1 still waits for frame 2");
        w.set_total(2);
        assert_eq!(ready.try_recv().unwrap().index, 1);
        assert!(ready.recv().is_err());
    }

    #[test]
    fn window_with_nothing_to_release_is_closed_at_once() {
        let (_w, ready) = Window::new(2, 0);
        assert!(ready.recv().is_err());
    }

    #[test]
    fn window_forgets_detections_nobody_needs_any_more() {
        let (w, ready) = Window::new(1, 6);
        for i in 0..4 {
            w.insert(i, vec![], vec![fake_face()]);
        }
        // frames 0, 1 and 2 were released (each needed the frame after it); radius 1: frames before 2 can go
        assert_eq!(ready.try_iter().count(), 3);
        assert_eq!(
            w.state.lock().detected.keys().copied().collect::<Vec<_>>(),
            [2, 3]
        );
    }

    /// The abort signal wakes a thread that is blocked on a channel, and a plain cancel does not.
    #[test]
    fn abort_wakes_blocked_threads_and_follows_the_user() {
        let user = CancellationToken::new();
        let abort = Abort::new(&user);
        let (_keep_open, never_sends) = bounded::<()>(0);
        std::thread::scope(|scope| {
            let woken = scope.spawn(
                || select! { recv(never_sends) -> _ => false, recv(abort.signal) -> _ => true },
            );
            std::thread::sleep(Duration::from_millis(50));
            assert!(!woken.is_finished());
            abort.trigger();
            assert!(woken.join().unwrap());
        });
        assert!(abort.is_set());
        assert!(
            !user.is_cancelled(),
            "aborting a run does not cancel the user's token"
        );
        let abort = Abort::new(&user);
        user.cancel();
        assert!(abort.is_set(), "cancelling the user's token aborts the run");
    }
}
