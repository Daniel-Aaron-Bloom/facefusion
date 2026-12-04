//! Where things live and how the server is told to behave. Read from the environment once, at startup, and passed
//! down: nothing else in the program looks at environment variables.

use anyhow::{Context, Result};
use std::{
    net::SocketAddr,
    path::{Path, PathBuf},
};

#[derive(Clone, Debug)]
pub struct Config {
    /// Listen address of the web server.
    pub addr: SocketAddr,
    /// Model files (downloaded on first use).
    pub models_dir: PathBuf,
    /// Uploads and finished outputs of runs.
    pub work_dir: PathBuf,
    /// Compiled-model caches of the execution providers.
    pub cache_dir: PathBuf,
    /// Persistent job folders.
    pub jobs_dir: PathBuf,
    /// Benchmark clips.
    pub examples_dir: PathBuf,
    /// Pin every model to the CPU provider (debugging, exact comparisons).
    pub cpu_only: bool,
    /// This program, run again to try CoreML setups in a process of its own (see `coreml::run_trials`). `None` (the
    /// tests) runs every model with the setup it starts with.
    pub tuner: Option<PathBuf>,
}

impl Config {
    /// The defaults, with every directory under `root`.
    pub fn under(root: &Path) -> Self {
        Self {
            addr: SocketAddr::from(([127, 0, 0, 1], 7860)),
            models_dir: root.join(".assets/models"),
            work_dir: root.join(".ff_tmp"),
            cache_dir: root.join(".caches"),
            jobs_dir: root.join(".jobs"),
            examples_dir: root.join(".assets/examples"),
            cpu_only: false,
            tuner: None,
        }
    }

    /// The defaults (relative to the working directory), overridden by the `FACEFUSION_*` variables.
    pub fn from_env() -> Result<Self> {
        Self::from_vars(|name| std::env::var(name).ok())
    }

    fn from_vars(var: impl Fn(&str) -> Option<String>) -> Result<Self> {
        let mut config = Self::under(Path::new(""));
        let path = |name: &str, default: &mut PathBuf| {
            if let Some(value) = var(name) {
                *default = PathBuf::from(value);
            }
        };
        path("FACEFUSION_MODELS", &mut config.models_dir);
        path("FACEFUSION_TEMP", &mut config.work_dir);
        path("FACEFUSION_CACHE", &mut config.cache_dir);
        path("FACEFUSION_JOBS", &mut config.jobs_dir);
        path("FACEFUSION_EXAMPLES", &mut config.examples_dir);
        if let Some(addr) = var("FACEFUSION_ADDR") {
            config.addr = addr.parse().with_context(|| {
                format!("FACEFUSION_ADDR `{addr}` is not an address like 127.0.0.1:7860")
            })?;
        }
        config.cpu_only = var("FACEFUSION_PROVIDERS").is_some_and(|v| v == "cpu");
        Ok(config)
    }

    pub fn uploads_dir(&self) -> PathBuf {
        self.work_dir.join("uploads")
    }

    pub fn outputs_dir(&self) -> PathBuf {
        self.work_dir.join("outputs")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn variables_override_the_defaults() {
        let vars = |name: &str| match name {
            "FACEFUSION_MODELS" => Some("/models".to_string()),
            "FACEFUSION_ADDR" => Some("0.0.0.0:80".to_string()),
            "FACEFUSION_PROVIDERS" => Some("cpu".to_string()),
            _ => None,
        };
        let config = Config::from_vars(vars).unwrap();
        assert_eq!(config.models_dir, Path::new("/models"));
        assert_eq!(config.addr, SocketAddr::from(([0, 0, 0, 0], 80)));
        assert!(config.cpu_only);
        assert_eq!(config.jobs_dir, Path::new(".jobs"));
        assert_eq!(config.outputs_dir(), Path::new(".ff_tmp/outputs"));
        assert!(!Config::from_vars(|_| None).unwrap().cpu_only);
    }

    #[test]
    fn a_listen_address_that_is_not_one_is_refused_at_startup() {
        let error = Config::from_vars(|name| {
            (name == "FACEFUSION_ADDR").then(|| "not-an-address".to_string())
        })
        .unwrap_err();
        assert!(error.to_string().contains("FACEFUSION_ADDR"), "{error}");
    }
}
