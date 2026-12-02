//! Which models stay in video memory when they do not all fit, and which one gives way when another needs the room.
//!
//! The engine keeps the models a run needs loaded, and nothing here changes that while they fit. When they do not, the
//! least recently used model that nobody is running gives way, and is loaded again the next time it is asked for. The
//! decisions are made here, on plain numbers, so that they can be tested without a GPU; [`crate::engine::Engine`] does
//! the loading and unloading.

use crate::unit_id::UnitId;
use parking_lot::{Condvar, Mutex};
use std::{
    process::Command,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
};

pub const MIB: u64 = 1 << 20;

/// What a model is expected to hold on the device once it is loaded: its weights, the working memory its runs allocate
/// and what the provider keeps for the session, for each of its `copies`. A guess. It only decides how early models
/// give way and how many have to; a run that still runs out of memory makes the engine free more, see
/// [`is_out_of_memory`].
pub fn estimate(file_bytes: u64, copies: usize) -> u64 {
    copies.max(1) as u64 * (file_bytes + file_bytes / 2 + 192 * MIB)
}

/// A loaded model, as far as deciding what to drop is concerned.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Resident {
    pub id: UnitId,
    pub bytes: u64,
    /// Larger is more recent.
    pub last_used: u64,
    /// Nothing is running on it, so it can be dropped now.
    pub idle: bool,
}

/// Whether a model of `need` bytes fits in `limit` once every idle model is dropped (see [`victims`]).
pub fn fits(resident: &[Resident], reserved: u64, need: u64, limit: u64) -> bool {
    let kept: u64 = resident.iter().filter(|r| !r.idle).map(|r| r.bytes).sum();
    kept + reserved + need <= limit
}

/// Which of `resident` to drop so that a model of `need` bytes fits in `limit`, least recently used first. `reserved` is
/// what loads under way are going to take. Only idle models are dropped; if that is not enough, all of them are: the
/// model is then tried on what is left (the estimate may be too pessimistic), and what is still running is left alone.
pub fn victims(resident: &[Resident], reserved: u64, need: u64, limit: u64) -> Vec<UnitId> {
    let used = resident.iter().map(|r| r.bytes).sum::<u64>() + reserved;
    let mut over = (used + need).saturating_sub(limit);
    let mut idle: Vec<&Resident> = resident.iter().filter(|r| r.idle && r.bytes > 0).collect();
    idle.sort_by_key(|r| r.last_used);
    let mut dropped = Vec::new();
    for r in idle {
        if over == 0 {
            break;
        }
        over = over.saturating_sub(r.bytes);
        dropped.push(r.id.clone());
    }
    dropped
}

/// Whether an error message says the device ran out of memory (ONNX Runtime wraps the provider's own wording, which
/// differs between CUDA, cuDNN, cuBLAS, TensorRT, ROCm and DirectML).
pub fn is_out_of_memory(message: &str) -> bool {
    let message = message.to_ascii_lowercase();
    [
        "out of memory",
        "failed to allocate memory",
        "cudaerrormemoryallocation",
        "cuda failure 2:",
        "alloc_failed",
        "hiperroroutofmemory",
        "e_outofmemory",
        "bad_alloc",
        "not enough memory",
    ]
    .iter()
    .any(|needle| message.contains(needle))
}

/// How much memory a device has.
pub trait MemoryProbe: Send + Sync {
    /// `(free, total)` bytes of GPU number `device`; `None` when there is no way to tell.
    fn free_and_total(&self, device: u32) -> Option<(u64, u64)>;
}

/// Asks `nvidia-smi`, which is what the CUDA settings already use to name the cards. A call takes tens of
/// milliseconds, so it is only made when a model is about to be loaded.
pub struct NvidiaSmi;

impl MemoryProbe for NvidiaSmi {
    fn free_and_total(&self, device: u32) -> Option<(u64, u64)> {
        let out = Command::new("nvidia-smi")
            .args([
                "--query-gpu=memory.free,memory.total",
                "--format=csv,noheader,nounits",
                "-i",
            ])
            .arg(device.to_string())
            .output()
            .ok()
            .filter(|o| o.status.success())?;
        parse_smi(&String::from_utf8_lossy(&out.stdout))
    }
}

/// `"10240, 12288"` (MiB, as `nvidia-smi` prints it) as `(free, total)` bytes.
pub fn parse_smi(text: &str) -> Option<(u64, u64)> {
    let (free, total) = text.lines().next()?.split_once(',')?;
    Some((
        free.trim().parse::<u64>().ok()? * MIB,
        total.trim().parse::<u64>().ok()? * MIB,
    ))
}

/// What the card keeps for itself and other programs: the driver's context, the desktop. A sixteenth of it, at least 384 MiB.
fn headroom(total: u64) -> u64 {
    (total / 16).max(384 * MIB)
}

/// Loads that count on a limit take turns: one starts when the one before it is in use, so that it sees the room that
/// one left (and can drop it if it has to). A [`Turn`] is passed from the build to the install and ends there.
#[derive(Default)]
pub struct Turns {
    busy: Mutex<bool>,
    freed: Condvar,
}

impl Turns {
    /// Wait for the turn before this one to end.
    pub fn take(self: &Arc<Self>) -> Turn {
        let mut busy = self.busy.lock();
        while *busy {
            self.freed.wait(&mut busy);
        }
        *busy = true;
        Turn(self.clone())
    }
}

#[must_use]
pub struct Turn(Arc<Turns>);

impl Drop for Turn {
    fn drop(&mut self) {
        *self.0.busy.lock() = false;
        self.0.freed.notify_one();
    }
}

/// How much video memory models may take, and what loads under way have claimed of it.
pub struct Memory {
    /// What the user allows, in bytes; 0 asks the device.
    fixed: AtomicU64,
    probe: Box<dyn MemoryProbe>,
    /// Bytes promised to loads that have not finished, see [`Memory::claim`].
    claimed: Arc<Mutex<u64>>,
}

impl Memory {
    pub fn new(probe: Box<dyn MemoryProbe>) -> Self {
        Self {
            fixed: AtomicU64::new(0),
            probe,
            claimed: Arc::default(),
        }
    }

    /// Cap what models take at `mib` MiB (0: whatever the device has free).
    pub fn set_limit_mib(&self, mib: u64) {
        self.fixed.store(mib * MIB, Ordering::Relaxed);
    }

    /// How many bytes models may take in all, `held` of which they take now. `None`: no limit is known (no cap was set
    /// and the device cannot be asked, as on the CPU and on unified memory), and nothing is ever dropped.
    pub fn limit(&self, device: Option<u32>, held: u64) -> Option<u64> {
        match self.fixed.load(Ordering::Relaxed) {
            0 => {
                let (free, total) = self.probe.free_and_total(device?)?;
                Some((free + held).saturating_sub(headroom(total)))
            }
            fixed => Some(fixed),
        }
    }

    /// Whether there may be a limit: a cap was set, or the device can be asked.
    pub fn may_limit(&self, device: Option<u32>) -> bool {
        device.is_some() || self.fixed.load(Ordering::Relaxed) != 0
    }

    pub fn claimed(&self) -> u64 {
        *self.claimed.lock()
    }

    /// Promise `bytes` to a load that is starting. The claim ends when the returned guard is dropped, which is when the
    /// model is counted as loaded (or has been thrown away), so that no load can count on room that one is about to take.
    pub fn claim(&self, bytes: u64) -> Claim {
        *self.claimed.lock() += bytes;
        Claim {
            claimed: self.claimed.clone(),
            bytes,
        }
    }
}

#[must_use]
pub struct Claim {
    claimed: Arc<Mutex<u64>>,
    bytes: u64,
}

impl Drop for Claim {
    fn drop(&mut self) {
        let mut claimed = self.claimed.lock();
        *claimed = claimed.saturating_sub(self.bytes);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::options::Module;

    fn model(name: &str, mib: u64, last_used: u64, idle: bool) -> Resident {
        Resident {
            id: UnitId::new(Module::FaceSwapper, name),
            bytes: mib * MIB,
            last_used,
            idle,
        }
    }

    fn names(ids: &[UnitId]) -> Vec<&str> {
        ids.iter().map(UnitId::model).collect()
    }

    #[test]
    fn nothing_is_dropped_while_everything_fits() {
        let resident = [model("a", 400, 1, true), model("b", 400, 2, true)];
        assert_eq!(victims(&resident, 0, 200 * MIB, 1000 * MIB), []);
        assert_eq!(victims(&resident, 0, 200 * MIB, 1000 * MIB), []);
    }

    #[test]
    fn the_least_recently_used_idle_model_goes_first() {
        let resident = [
            model("new", 400, 9, true),
            model("old", 400, 1, true),
            model("mid", 400, 5, true),
        ];
        assert_eq!(
            names(&victims(&resident, 0, 400 * MIB, 1200 * MIB)),
            ["old"]
        );
        assert_eq!(
            names(&victims(&resident, 0, 800 * MIB, 1200 * MIB)),
            ["old", "mid"]
        );
    }

    #[test]
    fn models_that_are_running_stay_and_the_rest_make_what_room_they_can() {
        let resident = [model("busy", 600, 1, false), model("idle", 300, 2, true)];
        // dropping the idle one is not enough for 800, but the model may fit anyway: it is tried on what is left
        assert_eq!(
            names(&victims(&resident, 0, 800 * MIB, 1000 * MIB)),
            ["idle"]
        );
    }

    #[test]
    fn a_model_fits_when_the_idle_ones_are_dropped() {
        let resident = [model("busy", 600, 1, false), model("idle", 300, 2, true)];
        assert!(fits(&resident, 0, 400 * MIB, 1000 * MIB));
        assert!(!fits(&resident, 0, 500 * MIB, 1000 * MIB));
        assert!(!fits(&resident, 100 * MIB, 400 * MIB, 1000 * MIB));
    }

    #[test]
    fn what_loads_under_way_have_claimed_counts() {
        let resident = [model("a", 400, 1, true)];
        assert_eq!(
            names(&victims(&resident, 500 * MIB, 200 * MIB, 800 * MIB)),
            ["a"]
        );
    }

    #[test]
    fn models_that_hold_no_device_memory_are_never_dropped() {
        let resident = [model("cpu", 0, 1, true), model("gpu", 500, 2, true)];
        assert_eq!(names(&victims(&resident, 0, 300 * MIB, 600 * MIB)), ["gpu"]);
    }

    #[test]
    fn a_cap_is_used_as_it_is_and_without_one_the_device_decides() {
        struct Fake(Option<(u64, u64)>);
        impl MemoryProbe for Fake {
            fn free_and_total(&self, _: u32) -> Option<(u64, u64)> {
                self.0
            }
        }
        let memory = Memory::new(Box::new(Fake(Some((6000 * MIB, 8000 * MIB)))));
        // what we hold is available to us again, the headroom (a sixteenth: 500 MiB) is not
        assert_eq!(memory.limit(Some(0), 1000 * MIB), Some(6500 * MIB));
        assert_eq!(memory.limit(None, 1000 * MIB), None, "no device to ask");
        memory.set_limit_mib(3000);
        assert_eq!(memory.limit(None, 0), Some(3000 * MIB));
        let unknown = Memory::new(Box::new(Fake(None)));
        assert_eq!(unknown.limit(Some(0), 0), None);
    }

    #[test]
    fn the_headroom_is_at_least_384_mib() {
        assert_eq!(headroom(2000 * MIB), 384 * MIB);
        assert_eq!(headroom(24_000 * MIB), 1500 * MIB);
    }

    #[test]
    fn loads_take_turns() {
        let turns = Arc::new(Turns::default());
        let first = turns.take();
        let (started, waiting) = std::sync::mpsc::channel();
        let second = std::thread::spawn({
            let turns = turns.clone();
            move || {
                let turn = turns.take();
                started.send(()).unwrap();
                drop(turn);
            }
        });
        assert!(
            waiting
                .recv_timeout(std::time::Duration::from_millis(100))
                .is_err(),
            "the second load went ahead of the first"
        );
        drop(first);
        waiting
            .recv_timeout(std::time::Duration::from_secs(5))
            .unwrap();
        second.join().unwrap();
    }

    #[test]
    fn claims_end_when_they_are_dropped() {
        let memory = Memory::new(Box::new(NvidiaSmi));
        let first = memory.claim(100);
        let second = memory.claim(50);
        assert_eq!(memory.claimed(), 150);
        drop(first);
        assert_eq!(memory.claimed(), 50);
        drop(second);
        assert_eq!(memory.claimed(), 0);
    }

    #[test]
    fn nvidia_smi_output_is_read() {
        assert_eq!(
            parse_smi("10240, 12288\n"),
            Some((10240 * MIB, 12288 * MIB))
        );
        assert_eq!(parse_smi(""), None);
        assert_eq!(parse_smi("[N/A], 12288"), None);
    }

    #[test]
    fn out_of_memory_is_told_from_other_failures() {
        for message in [
            "CUDA failure 2: out of memory ; GPU=0 ; hostname=x",
            "Failed to allocate memory for requested buffer of size 1073741824",
            "Non-zero status code returned while running Conv node. CUDNN failure 2: CUDNN_STATUS_ALLOC_FAILED",
            "DML: E_OUTOFMEMORY",
            "std::bad_alloc",
        ] {
            assert!(is_out_of_memory(message), "{message}");
        }
        assert!(!is_out_of_memory("invalid input shape for Conv"));
        assert!(!is_out_of_memory(
            "CUDA failure 700: an illegal memory access"
        ));
    }

    #[test]
    fn the_estimate_grows_with_the_copies() {
        assert_eq!(estimate(0, 1), 192 * MIB);
        assert_eq!(estimate(400 * MIB, 2), 2 * (600 + 192) * MIB);
    }
}
