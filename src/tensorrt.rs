//! TensorRT builds an engine (a GPU-specific compiled model) the first time it sees a model, which takes seconds to
//! minutes. Two builds are kept apart so the first one does not make anybody wait for the second:
//!
//! * [`Level::Fast`] (optimisation level 0) is built when a model is first needed, and is what runs until the
//!   second one exists.
//! * [`Level::Tuned`] (level 3, TensorRT's default) is built in the background and swapped in when it is done.
//!
//! The engine cache of ONNX Runtime does not know the optimisation level, so each level gets its own file name prefix.
//! What this module adds is the part ONNX Runtime does not tell us: whether the engine of a model *exists* already
//! (so that a load can say "compiling" instead of "loading", and so that nothing is built twice), and which models
//! have been used before (so that they can be built ahead of time).

use crate::{registry::Unit, unit_id::UnitId};
use parking_lot::Mutex;
use std::{
    collections::BTreeSet,
    fmt,
    path::{Path, PathBuf},
    time::UNIX_EPOCH,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Level {
    Fast,
    Tuned,
}

impl Level {
    /// TensorRT's `builderOptimizationLevel`.
    pub const fn optimization(self) -> u8 {
        match self {
            Self::Fast => 0,
            Self::Tuned => 3,
        }
    }

    /// Start of the engine file names of this level in the cache folder.
    pub const fn prefix(self) -> &'static str {
        match self {
            Self::Fast => "o0",
            Self::Tuned => "o3",
        }
    }
}

impl fmt::Display for Level {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Fast => "fast",
            Self::Tuned => "tuned",
        })
    }
}

/// What is known on disk about the engines: which are built, and which models have been used.
pub struct Tracker {
    dir: PathBuf,
    used: Mutex<BTreeSet<UnitId>>,
}

impl Tracker {
    /// `cache_dir` is the engine cache folder (`<FACEFUSION_CACHE>/tensorrt`).
    pub fn new(cache_dir: &Path) -> Self {
        let dir = cache_dir.to_path_buf();
        let used = std::fs::read_to_string(dir.join("used.txt"))
            .unwrap_or_default()
            .lines()
            .filter_map(|line| line.trim().parse().ok())
            .collect();
        Self {
            dir,
            used: Mutex::new(used),
        }
    }

    /// Whether the engine of `unit` at `level` was built for these model files and this GPU. A changed model file or
    /// another GPU invalidates it (ONNX Runtime then compiles again, so the answer has to be "no").
    pub fn is_built(&self, unit: &Unit, models: &Path, device: u32, level: Level) -> bool {
        std::fs::read_to_string(self.stamp_path(&unit.id, level))
            .is_ok_and(|saved| saved == fingerprint(unit, models, device))
    }

    pub fn mark_built(&self, unit: &Unit, models: &Path, device: u32, level: Level) {
        let path = self.stamp_path(&unit.id, level);
        let written = path
            .parent()
            .map_or(Ok(()), std::fs::create_dir_all)
            .and_then(|()| std::fs::write(&path, fingerprint(unit, models, device)));
        if let Err(e) = written {
            tracing::warn!("cannot record the {level} engine of {}: {e}", unit.id);
        }
    }

    /// Note that `id` was loaded, so that it can be built ahead of time on later runs.
    pub fn remember(&self, id: &UnitId) {
        use std::fmt::Write as _;
        let mut used = self.used.lock();
        if used.insert(id.clone()) {
            let text = used.iter().fold(String::new(), |mut text, id| {
                let _ = writeln!(text, "{id}");
                text
            });
            let written = std::fs::create_dir_all(&self.dir)
                .and_then(|()| std::fs::write(self.dir.join("used.txt"), text));
            if let Err(e) = written {
                tracing::warn!("cannot record that {id} was used: {e}");
            }
        }
    }

    /// The models that were loaded on this machine before.
    pub fn used(&self) -> Vec<UnitId> {
        self.used.lock().iter().cloned().collect()
    }

    fn stamp_path(&self, id: &UnitId, level: Level) -> PathBuf {
        // `:` is not allowed in Windows file names
        let name = id.to_string().replace(':', "__");
        self.dir.join("built").join(format!("{name}.{level}"))
    }
}

/// Everything an engine depends on that is not in ONNX Runtime's own cache key: the model files (name, size and
/// modification time), the GPU model and which one it is.
fn fingerprint(unit: &Unit, models: &Path, device: u32) -> String {
    use std::fmt::Write as _;
    let mut text = format!(
        "device {device} {:?}\n",
        crate::providers::nvidia_gpu_names()
    );
    for file in &unit.files {
        let meta = std::fs::metadata(models.join(&file.source_path)).ok();
        let modified = meta
            .as_ref()
            .and_then(|m| m.modified().ok())
            .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
            .map_or(0, |d| d.as_secs());
        let _ = writeln!(
            text,
            "{} {} {modified}",
            file.source_path.display(),
            meta.map_or(0, |m| m.len())
        );
    }
    text
}

/// A build the background worker can do.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Job {
    pub unit: UnitId,
    pub level: Level,
    /// The model is loaded and in use: swap the new engine in when it is built. Otherwise it is built ahead of time
    /// and thrown away (the engine stays in the cache).
    pub swap_in: bool,
}

/// What the worker should build next, or `None` when everything wanted exists.
///
/// In order: the tuned engine of a model in use, then the fast engine of a model used before, then its tuned engine.
/// (The fast engine of a model that is being loaded now is not a job: the load itself waits for it.)
/// `loaded` are the models in use, `idle` the ones used before that are not in use; `built` and `settled` say whether
/// an engine exists and whether a build was already tried (or is not possible) this run.
pub fn pick_job(
    loaded: &[UnitId],
    idle: &[UnitId],
    built: impl Fn(&UnitId, Level) -> bool,
    settled: impl Fn(&UnitId, Level) -> bool,
) -> Option<Job> {
    let wanted = |unit: &UnitId, level| !built(unit, level) && !settled(unit, level);
    let job = |unit: &UnitId, level, swap_in| {
        Some(Job {
            unit: unit.clone(),
            level,
            swap_in,
        })
    };
    if let Some(unit) = loaded.iter().find(|u| wanted(u, Level::Tuned)) {
        return job(unit, Level::Tuned, true);
    }
    // a tuned engine makes the fast one pointless
    if let Some(unit) = idle
        .iter()
        .find(|u| !built(u, Level::Tuned) && wanted(u, Level::Fast))
    {
        return job(unit, Level::Fast, false);
    }
    let unit = idle.iter().find(|u| wanted(u, Level::Tuned))?;
    job(unit, Level::Tuned, false)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    fn id(text: &str) -> UnitId {
        text.parse().unwrap()
    }

    const SWAPPER: &str = "face_swapper:hyperswap_1a_256";
    const ENHANCER: &str = "face_enhancer:gfpgan_1_4";
    const REMOVER: &str = "background_remover:modnet";

    fn pick(
        loaded: &[&str],
        idle: &[&str],
        built: &[(&str, Level)],
        settled: &[(&str, Level)],
    ) -> Option<(String, Level, bool)> {
        let set = |pairs: &[(&str, Level)]| -> HashSet<(UnitId, Level)> {
            pairs.iter().map(|(u, l)| (id(u), *l)).collect()
        };
        let (built, settled) = (set(built), set(settled));
        let ids = |v: &[&str]| v.iter().map(|u| id(u)).collect::<Vec<_>>();
        pick_job(
            &ids(loaded),
            &ids(idle),
            |u, l| built.contains(&(u.clone(), l)),
            |u, l| settled.contains(&(u.clone(), l)),
        )
        .map(|j| (j.unit.to_string(), j.level, j.swap_in))
    }

    #[test]
    fn models_in_use_come_before_models_used_before() {
        assert_eq!(
            pick(&[SWAPPER], &[ENHANCER], &[], &[]),
            Some((SWAPPER.into(), Level::Tuned, true))
        );
    }

    #[test]
    fn fast_engines_of_idle_models_come_before_their_tuned_ones() {
        assert_eq!(
            pick(&[], &[ENHANCER, REMOVER], &[(ENHANCER, Level::Fast)], &[]),
            Some((REMOVER.into(), Level::Fast, false)),
            "the remover has nothing yet, the enhancer is usable"
        );
        assert_eq!(
            pick(
                &[],
                &[ENHANCER, REMOVER],
                &[(ENHANCER, Level::Fast), (REMOVER, Level::Fast)],
                &[]
            ),
            Some((ENHANCER.into(), Level::Tuned, false))
        );
    }

    #[test]
    fn a_tuned_engine_needs_no_fast_one() {
        assert_eq!(
            pick(&[], &[ENHANCER], &[(ENHANCER, Level::Tuned)], &[]),
            None
        );
    }

    #[test]
    fn what_was_tried_is_not_tried_again() {
        assert_eq!(
            pick(&[SWAPPER], &[], &[], &[(SWAPPER, Level::Tuned)]),
            None,
            "a failed or impossible build must not loop"
        );
        assert_eq!(pick(&[], &[], &[], &[]), None);
    }

    #[test]
    fn the_fast_and_the_tuned_engine_do_not_share_cache_files() {
        assert_ne!(Level::Fast.prefix(), Level::Tuned.prefix());
        assert!(Level::Fast.optimization() < Level::Tuned.optimization());
    }

    #[test]
    fn engines_are_remembered_until_their_model_file_changes() {
        let dir = std::env::temp_dir().join(format!("ff-tracker-{}", std::process::id()));
        let models = dir.join("models");
        std::fs::create_dir_all(&models).unwrap();
        std::fs::write(models.join("m.onnx"), b"one").unwrap();
        let registry = crate::registry::Registry::load(models.clone()).unwrap();
        let unit = registry
            .unit(&id("face_detector:yolo_face"))
            .expect("a model of the registry")
            .clone();
        // the registry's own file name, so write the file it expects
        let file = models.join(&unit.files[0].source_path);
        std::fs::write(&file, b"one").unwrap();

        let tracker = Tracker::new(&dir.join("tensorrt"));
        assert!(!tracker.is_built(&unit, &models, 0, Level::Fast));
        tracker.mark_built(&unit, &models, 0, Level::Fast);
        assert!(tracker.is_built(&unit, &models, 0, Level::Fast));
        assert!(!tracker.is_built(&unit, &models, 0, Level::Tuned));
        assert!(
            !tracker.is_built(&unit, &models, 1, Level::Fast),
            "other GPU"
        );
        std::fs::write(&file, b"two, longer").unwrap();
        assert!(
            !tracker.is_built(&unit, &models, 0, Level::Fast),
            "new file"
        );

        tracker.remember(&unit.id);
        assert_eq!(
            Tracker::new(&dir.join("tensorrt")).used(),
            std::slice::from_ref(&unit.id),
            "the history survives a restart"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }
}
