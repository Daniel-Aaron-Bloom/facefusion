//! Benchmark: run the current processor settings over the standard example
//! clips at several resolutions and report timings, so setups can be compared like-for-like.

use crate::ranged::{Percent, Scale, Unit};
use crate::{
    AppState,
    control::Control,
    download,
    file_name::FileName,
    media::{Container, Media},
    options::{BenchmarkMode, Processor, Resolution, VideoPreset},
    pipeline::{self, RunRequest},
    registry::Remote,
    settings::Settings,
};
use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use std::{path::PathBuf, sync::Arc, time::Instant};
use tokio::sync::watch;

#[derive(Clone, Debug, Deserialize)]
pub struct Request {
    pub settings: Settings,
    pub resolutions: Vec<Resolution>,
    pub cycles: u32,
    pub mode: BenchmarkMode,
}

#[derive(Clone, Debug, Serialize)]
pub struct Row {
    pub resolution: Resolution,
    pub frames: u64,
    pub cycles: u32,
    pub average_run: f64,
    pub fastest_run: f64,
    pub slowest_run: f64,
    /// Frames processed per second over all timed cycles.
    pub relative_fps: f64,
}

#[derive(Clone, Debug, Serialize)]
pub struct State {
    pub running: bool,
    /// What is happening right now ("downloading examples", "720p · cycle 2/3", …).
    pub current: Option<String>,
    pub mode: BenchmarkMode,
    pub processors: Vec<Processor>,
    pub results: Vec<Row>,
    pub error: Option<String>,
}

impl Default for State {
    fn default() -> Self {
        Self {
            running: false,
            current: None,
            mode: BenchmarkMode::Warm,
            processors: Vec::new(),
            results: Vec::new(),
            error: None,
        }
    }
}

pub struct Benchmark {
    tx: watch::Sender<State>,
}

impl Default for Benchmark {
    fn default() -> Self {
        Self {
            tx: watch::channel(State::default()).0,
        }
    }
}

impl Benchmark {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn subscribe(&self) -> watch::Receiver<State> {
        self.tx.subscribe()
    }

    fn set(&self, f: impl FnOnce(&mut State)) {
        self.tx.send_modify(f);
    }

    /// A new benchmark is requested: the last one's results and error are gone.
    fn begin(&self, req: &Request) {
        self.set(|s| {
            *s = State {
                mode: req.mode,
                processors: req.settings.processors.clone(),
                ..Default::default()
            }
        });
    }

    /// The benchmark is over; `error` is why it failed (nothing for a benchmark that was cancelled).
    pub fn finish(&self, error: Option<String>) {
        self.set(|s| {
            s.running = false;
            s.current = None;
            s.error = error;
        });
    }
}

/// The clips a benchmark runs on, all present on disk.
pub struct Examples {
    sources: Vec<PathBuf>,
    /// One per chosen resolution, smallest first.
    targets: Vec<(Resolution, PathBuf)>,
}

/// Download `file` from the examples release unless it is already there.
async fn ensure_example(app: &AppState, file: &str) -> Result<PathBuf> {
    let path = app.config.examples_dir.join(file);
    if path.metadata().is_ok_and(|m| m.len() > 0) {
        return Ok(path);
    }
    let remote = Remote::Repo {
        base: "examples-3.0.0".into(),
        file: file.into(),
    };
    download::fetch(
        app.readiness.client(),
        &app.work.registry,
        &remote,
        &path,
        |_, _| {},
    )
    .await?;
    Ok(path)
}

/// Start a benchmark: check the request and fetch the clips it needs. The run itself is [`run`], on a blocking thread.
pub async fn fetch_examples(app: &AppState, req: &Request) -> Result<Examples> {
    app.benchmark.begin(req);
    // smallest first, whatever order the client sent them in, each once
    let resolutions: Vec<Resolution> = Resolution::ALL
        .iter()
        .copied()
        .filter(|r| req.resolutions.contains(r))
        .collect();
    if resolutions.is_empty() {
        bail!("choose at least one resolution");
    }
    app.benchmark
        .set(|st| st.current = Some("downloading example files".into()));
    let sources = vec![
        ensure_example(app, "source.jpg").await?,
        ensure_example(app, "source.mp3").await?,
    ];
    let mut targets = Vec::new();
    for r in resolutions {
        targets.push((r, ensure_example(app, &format!("target-{r}.mp4")).await?));
    }
    Ok(Examples { sources, targets })
}

pub fn stats(times: &[f64], frames: u64) -> (f64, f64, f64, f64) {
    let round = |v: f64| (v * 100.0).round() / 100.0;
    let sum: f64 = times.iter().sum();
    let average = sum / times.len() as f64;
    let fastest = times.iter().copied().fold(f64::MAX, f64::min);
    let slowest = times.iter().copied().fold(f64::MIN, f64::max);
    (
        round(average),
        round(fastest),
        round(slowest),
        round(frames as f64 * times.len() as f64 / sum),
    )
}

pub fn run(
    app: &Arc<AppState>,
    req: &Request,
    examples: &Examples,
    control: Control,
) -> Result<()> {
    app.benchmark.set(|s| s.running = true);
    let result = run_inner(app, req, examples, control);
    let error = result
        .as_ref()
        .err()
        .filter(|_| !control.is_cancelled())
        .map(|e| format!("{e:#}"));
    app.benchmark.finish(error);
    result
}

fn run_inner(
    app: &Arc<AppState>,
    req: &Request,
    examples: &Examples,
    control: Control,
) -> Result<()> {
    let bench = &app.benchmark;
    let Examples { sources, targets } = examples;
    let cycles = req.cycles.clamp(1, 10);

    // Fixed sources, no landmarker refinement, no audio, fastest encoder preset.
    let mut s = req.settings.clone();
    s.detector.landmarker_score = Unit::of(0.0);
    s.output.audio_volume = Percent::of(0);
    s.output.video_preset = VideoPreset::Ultrafast;
    s.output.video_fps = None;
    s.output.video_scale = Scale::of(1.0);
    s.output.trim_start = None;
    s.output.trim_end = None;
    s.selector.reference_frame_number = 0;

    control.progress(0.0, "starting");
    let passes = |warm: bool| (cycles + u32::from(warm)) as f32;
    let warm = req.mode == BenchmarkMode::Warm;
    let total_passes = targets.len() as f32 * passes(warm);
    let mut done_passes = 0.0f32;
    for (resolution, target) in targets {
        let frames = crate::video::probe(target)?.frames;
        let mut times = Vec::new();
        for pass in 0..(cycles + u32::from(warm)) {
            control.check()?;
            let is_warmup = warm && pass == 0;
            if !warm {
                app.work.voices.clear(); // cold: nothing carried over from the previous pass
                app.work.verdicts.clear();
            }
            let label = if is_warmup {
                format!("{resolution} · warm-up")
            } else {
                format!("{resolution} · cycle {}/{cycles}", pass + u32::from(!warm))
            };
            bench.set(|st| st.current = Some(label.clone()));
            let base = done_passes / total_passes;
            let span = 1.0 / total_passes;
            let started = Instant::now();
            let id: FileName = format!("bench-{resolution}-{pass}")
                .parse()
                .with_context(|| format!("benchmark {resolution} cannot name its output"))?;
            let request = RunRequest {
                settings: &s,
                sources,
                target,
                media: Media::Video(Container::Mp4),
                run_id: &id,
            };
            let out = control
                .remap(
                    |p, m| (base + p * span, format!("{label} · {m}")),
                    |part| pipeline::run(&app.work, &request, part),
                )
                .with_context(|| format!("benchmark {resolution} failed"))?;
            let elapsed = started.elapsed().as_secs_f64();
            let _ = std::fs::remove_file(app.work.outputs_dir().join(&out));
            if !is_warmup {
                times.push(elapsed);
            }
            done_passes += 1.0;
        }
        let (average_run, fastest_run, slowest_run, relative_fps) = stats(&times, frames);
        let row = Row {
            resolution: *resolution,
            frames,
            cycles,
            average_run,
            fastest_run,
            slowest_run,
            relative_fps,
        };
        bench.set(|st| st.results.push(row));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn statistics_follow_the_report() {
        // 270 frames, three cycles of 10 / 12 / 14 s
        let (avg, fastest, slowest, fps) = stats(&[10.0, 12.0, 14.0], 270);
        assert_eq!((avg, fastest, slowest), (12.0, 10.0, 14.0));
        assert_eq!(fps, 22.5); // 270 * 3 / 36
    }

    #[test]
    fn resolutions_are_ordered_and_filtered() {
        assert_eq!(Resolution::ALL.first(), Some(&Resolution::P240));
        assert!(Resolution::ALL.windows(2).all(|pair| pair[0] < pair[1]));
    }
}
