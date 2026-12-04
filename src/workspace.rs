//! What processing a run needs, and nothing of the server around it: the models, the registry that describes them,
//! where outputs go, and what is remembered between runs. `pipeline`, `video`, `audio` and `content_analyser` take
//! this instead of the whole application, so they can be used (and tested) without a job queue or a web server.

use crate::{
    audio::{VoiceFrames, VoiceKey},
    cache::Cache,
    client_id::ClientId,
    config::Config,
    engine::Engine,
    registry::Registry,
    video::VideoMeta,
};
use anyhow::Result;
use std::{
    path::{Path, PathBuf},
    sync::Arc,
};

pub struct Workspace {
    pub engine: Arc<Engine>,
    pub registry: Arc<Registry>,
    outputs: PathBuf,
    /// Content-analyser verdicts per file, so a re-run does not analyse the same target again.
    pub verdicts: Cache<(PathBuf, Option<(u64, u64)>), bool>,
    /// Vocal tracks of audio sources, as mel frames per video frame.
    pub voices: Cache<VoiceKey, Arc<VoiceFrames>>,
    /// What the probe said about each uploaded video, by upload id.
    pub videos: Cache<ClientId, VideoMeta>,
}

impl Workspace {
    pub fn new(config: &Config) -> Result<Self> {
        Ok(Self {
            registry: Arc::new(Registry::load(config.models_dir.clone())?),
            engine: Arc::new(
                Engine::new(config.cache_dir.clone(), config.cpu_only)?
                    .with_tuner(config.tuner.clone()),
            ),
            outputs: config.outputs_dir(),
            verdicts: Cache::new(256),
            voices: Cache::new(4),
            videos: Cache::new(256),
        })
    }

    pub fn outputs_dir(&self) -> &Path {
        &self.outputs
    }
}
