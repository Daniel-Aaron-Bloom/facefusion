//! FaceFusion: face swapping and enhancement for images, video and the live webcam, with a local web UI.
//!
//! The library holds everything; `main.rs` only reads the command line and the environment. The layers, bottom up:
//! `imgops`/`masks`/`draw` (pixels), `registry`/`unit_id`/`engine`/`infer` (models), `faces`/`processors`/`swapper`
//! (what the models are used for), `pipeline`/`video`/`audio`/`preview` (workflows), `jobs`/`jobstore`/`benchmark`
//! (work queue), `server`/`webcam` (HTTP).

mod app;
mod audio;
mod benchmark;
mod blank;
mod cache;
mod casting;
mod client_id;
mod config;
mod content_analyser;
pub mod control;
mod coreml;
mod download;
mod draw;
mod engine;
pub mod error;
mod faces;
mod ffmpeg;
pub mod file_name;
mod fsutil;
mod imgops;
mod infer;
mod job_id;
mod jobs;
mod jobstore;
mod live_portrait;
mod live_portrait_tables;
mod masks;
pub mod media;
mod model_name;
mod onnx_init;
mod options;
pub mod pipeline;
mod preview;
mod probe;
mod processors;
mod providers;
pub mod ranged;
mod readiness;
mod registry;
mod residency;
pub mod server;
pub mod settings;
mod swapper;
mod tensorrt;
mod unit_id;
mod uploads;
mod video;
mod webcam;
mod workspace;

pub use app::AppState;
pub use config::Config;
pub use coreml::{TRIAL_ARG as COREML_TRIAL_ARG, trial_main as coreml_trial_main};
