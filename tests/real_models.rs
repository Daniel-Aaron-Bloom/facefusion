//! The pipelines on the sample clip, with the real models and ffmpeg. Slow and machine dependent, so ignored by
//! default: `cargo test --release --test real_models -- --ignored --nocapture --test-threads=1`.
//!
//! Each run prints one `RESULT` line: the seconds it took and a digest of every decoded output frame. Two builds that
//! print the same digest produced the same pictures, which is what makes the timings comparable.

use facefusion::{
    AppState, Config,
    control::Control,
    error::{CancellationToken, RunError},
    file_name::FileName,
    media::{Container, ImageFormat, Media},
    pipeline::{self, RunRequest},
    settings::Settings,
};
use sha2::{Digest, Sha256};
use std::{
    path::{Path, PathBuf},
    process::Command,
    sync::{Arc, OnceLock},
    time::{Duration, Instant},
};

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

/// ONNX Runtime allows one environment per process, so every test shares one application (run them with
/// `--test-threads=1`: timings mean nothing while another run competes for the cores).
fn app() -> Arc<AppState> {
    static APP: OnceLock<(Arc<AppState>, tempfile::TempDir)> = OnceLock::new();
    APP.get_or_init(|| {
        let work = tempfile::tempdir().unwrap();
        let mut config = Config::under(&root());
        config.work_dir = work.path().to_path_buf();
        // a separate compiled-model cache, to rule the shared one out when digests move
        if let Ok(dir) = std::env::var("FACEFUSION_TEST_CACHE") {
            config.cache_dir = dir.into();
        }
        (AppState::new(config).unwrap().0, work)
    })
    .0
    .clone()
}

fn scratch() -> tempfile::TempDir {
    tempfile::tempdir().unwrap()
}

/// SHA-256 over ffmpeg's per-frame md5 list: any changed pixel changes it.
fn digest_of_frames(video: &Path) -> (String, usize) {
    let out = Command::new("ffmpeg")
        .args(["-v", "error", "-i"])
        .arg(video)
        .args(["-f", "framemd5", "-"])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let text = String::from_utf8(out.stdout).unwrap();
    // the header lines carry the file name and are not part of the pictures
    let frames: Vec<&str> = text.lines().filter(|l| !l.starts_with('#')).collect();
    let digest = Sha256::digest(frames.join("\n").as_bytes());
    (
        digest
            .iter()
            .take(8)
            .map(|b| format!("{b:02x}"))
            .collect::<Vec<_>>()
            .concat(),
        frames.len(),
    )
}

async fn prepared(app: &Arc<AppState>, settings: &Settings) {
    let units = settings.job_units();
    app.readiness.ensure(units.clone());
    app.readiness.wait_ready(&units).await.unwrap();
}

/// A run id (letters, digits and dashes) made from a test's name.
fn run_id(name: &str) -> FileName {
    name.replace(|c: char| !c.is_ascii_alphanumeric(), "-")
        .parse()
        .unwrap()
}

fn request<'a>(
    settings: &'a Settings,
    sources: &'a [PathBuf],
    target: &'a Path,
    id: &'a FileName,
) -> RunRequest<'a> {
    RunRequest {
        settings,
        sources,
        target,
        media: Media::Video(Container::Mp4),
        run_id: id,
    }
}

/// Streams of a file as `codec_type:duration` pairs, e.g. `video:10.8 audio:10.8`.
fn streams_of(video: &Path) -> String {
    let out = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-show_entries",
            "stream=codec_type,duration",
            "-of",
            "csv=p=0",
        ])
        .arg(video)
        .output()
        .unwrap();
    String::from_utf8_lossy(&out.stdout)
        .lines()
        .map(|l| l.split(',').rev().collect::<Vec<_>>().join(":"))
        .collect::<Vec<_>>()
        .join(" ")
}

async fn timed(name: &str, app: &Arc<AppState>, settings: Settings) {
    timed_with(
        name,
        app,
        settings,
        vec![root().join(".assets/examples/source.jpg")],
        root().join(".assets/examples/target-240p.mp4"),
    )
    .await;
}

async fn timed_with(
    name: &str,
    app: &Arc<AppState>,
    settings: Settings,
    sources: Vec<PathBuf>,
    target: PathBuf,
) -> String {
    prepared(app, &settings).await;
    let (app2, id) = (app.clone(), run_id(name));
    let started = Instant::now();
    let out = tokio::task::spawn_blocking(move || {
        let req = request(&settings, &sources, &target, &id);
        pipeline::run(&app2.work, &req, Control::quiet(&CancellationToken::new()))
    })
    .await
    .unwrap()
    .unwrap();
    let seconds = started.elapsed().as_secs_f64();
    let out_name = out;
    let (digest, frames) = digest_of_frames(&app.work.outputs_dir().join(&out_name));
    if let Ok(dir) = std::env::var("FACEFUSION_TEST_KEEP") {
        std::fs::create_dir_all(&dir).unwrap();
        let file = name.replace(|c: char| !c.is_ascii_alphanumeric(), "-");
        std::fs::copy(
            app.work.outputs_dir().join(&out_name),
            Path::new(&dir).join(format!("{file}.mp4")),
        )
        .unwrap();
    }
    println!(
        "RESULT {name}: {seconds:.2}s, {frames} frames, digest {digest}, streams {}",
        streams_of(&app.work.outputs_dir().join(&out_name))
    );
    digest
}

#[tokio::test(flavor = "multi_thread")]
#[ignore = "runs the real models and ffmpeg; needs .assets/models"]
async fn swap_every_frame() {
    let app = app();
    for threads in [1, 4, 8] {
        let settings = Settings {
            execution_thread_count: threads,
            ..Settings::default()
        };
        timed(&format!("swap, {threads} threads"), &app, settings).await;
    }
}

#[tokio::test(flavor = "multi_thread")]
#[ignore = "runs the real models and ffmpeg; needs .assets/models"]
async fn swap_with_the_face_tracker() {
    let app = app();
    for threads in [1, 4] {
        let mut settings = Settings {
            execution_thread_count: threads,
            ..Settings::default()
        };
        settings.selector.tracker_score = facefusion::ranged::Unit::of(0.3);
        settings.selector.target_frame_amount = 2;
        timed(&format!("tracked swap, {threads} threads"), &app, settings).await;
    }
}

/// The soundtrack comes back: the target's own, or the audio source's when one is given.
#[tokio::test(flavor = "multi_thread")]
#[ignore = "runs the real models and ffmpeg; needs .assets/models"]
async fn audio_is_restored() {
    let app = app();
    let work = scratch();
    let with_sound = work.path().join("with-sound.mp4");
    let status = Command::new("ffmpeg")
        .args(["-v", "error", "-y", "-i"])
        .arg(root().join(".assets/examples/target-240p.mp4"))
        .args([
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=11",
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-t",
            "10.8",
        ])
        .arg(&with_sound)
        .status()
        .unwrap();
    assert!(status.success());
    let image = root().join(".assets/examples/source.jpg");
    let settings = || Settings {
        execution_thread_count: 4,
        ..Settings::default()
    };
    timed_with(
        "target's own audio",
        &app,
        settings(),
        vec![image.clone()],
        with_sound.clone(),
    )
    .await;
    let mut trimmed = settings();
    trimmed.output.trim_start = Some(25);
    trimmed.output.trim_end = Some(100);
    timed_with(
        "target's own audio, trimmed",
        &app,
        trimmed,
        vec![image.clone()],
        with_sound,
    )
    .await;
    // the audio source replaces the (absent) soundtrack; the lip syncer is not selected, so it only travels along
    timed_with(
        "replacement audio",
        &app,
        settings(),
        vec![image, root().join(".assets/examples/source.mp3")],
        root().join(".assets/examples/target-240p.mp4"),
    )
    .await;
}

/// Cancelling must return promptly, say so, and leave no half-written video behind.
#[tokio::test(flavor = "multi_thread")]
#[ignore = "runs the real models and ffmpeg; needs .assets/models"]
async fn cancelling_stops_promptly_and_cleans_up() {
    let app = app();
    let settings = Settings {
        execution_thread_count: 4,
        ..Settings::default()
    };
    prepared(&app, &settings).await;
    let sources = [root().join(".assets/examples/source.jpg")];
    let target = root().join(".assets/examples/target-240p.mp4");
    let cancel = CancellationToken::new();
    let (app2, token) = (app.clone(), cancel.clone());
    let run = tokio::task::spawn_blocking(move || {
        let id = run_id("cancelled");
        let req = request(&settings, &sources, &target, &id);
        pipeline::run(&app2.work, &req, Control::quiet(&token))
    });
    tokio::time::sleep(Duration::from_millis(1500)).await;
    let asked = Instant::now();
    cancel.cancel();
    let error = run.await.unwrap().unwrap_err();
    println!(
        "RESULT cancel: returned {:.2}s after the request",
        asked.elapsed().as_secs_f64()
    );
    assert!(matches!(error, RunError::Cancelled(_)), "{error}");
    assert!(asked.elapsed() < Duration::from_secs(5));
    let left: Vec<_> = std::fs::read_dir(app.work.outputs_dir())
        .map(|d| {
            d.flatten()
                .map(|e| e.file_name().to_string_lossy().into_owned())
                .filter(|n| n.starts_with("cancelled"))
                .collect()
        })
        .unwrap_or_default();
    assert!(left.is_empty(), "left behind: {left:?}");
}

/// A frame that fails must end the run with that error, not hang the workers.
#[tokio::test(flavor = "multi_thread")]
#[ignore = "runs the real models and ffmpeg; needs .assets/models"]
async fn a_truncated_video_fails_instead_of_hanging() {
    let app = app();
    let settings = Settings {
        execution_thread_count: 4,
        ..Settings::default()
    };
    prepared(&app, &settings).await;
    let bytes = std::fs::read(root().join(".assets/examples/target-240p.mp4")).unwrap();
    let work = scratch();
    let cut = work.path().join("cut.mp4");
    std::fs::write(&cut, &bytes[..bytes.len() * 2 / 3]).unwrap();
    let sources = [root().join(".assets/examples/source.jpg")];
    let app2 = app.clone();
    let started = Instant::now();
    let result = tokio::time::timeout(
        Duration::from_secs(120),
        tokio::task::spawn_blocking(move || {
            let id = run_id("cut");
            let req = request(&settings, &sources, &cut, &id);
            pipeline::run(&app2.work, &req, Control::quiet(&CancellationToken::new()))
        }),
    )
    .await
    .expect("the run hung")
    .unwrap();
    println!(
        "RESULT truncated: {} after {:.2}s",
        result
            .as_ref()
            .map_or_else(|e| format!("{e:#}"), |_| "finished".to_string()),
        started.elapsed().as_secs_f64()
    );
}

/// Settings as the UI sends them: flat JSON, so this file does not depend on how `Settings` is laid out in the program.
fn settings(json: serde_json::Value) -> Settings {
    serde_json::from_value(json).unwrap()
}

/// A SHA-256 over the decoded pixels of an image file.
fn pixels_digest(path: &Path) -> String {
    let img = image::open(path).unwrap().to_rgba8();
    let digest = Sha256::digest(img.as_raw());
    format!(
        "{}x{} {}",
        img.width(),
        img.height(),
        digest
            .iter()
            .take(8)
            .map(|b| format!("{b:02x}"))
            .collect::<Vec<_>>()
            .concat()
    )
}

/// Every processor and the options that reach into shared code (masks, detection angles, margins), on one still.
/// Compare the digests of two builds to know a refactor did not change a pixel.
#[tokio::test(flavor = "multi_thread")]
#[ignore = "runs the real models and ffmpeg; needs .assets/models"]
async fn processors_on_a_still() {
    use serde_json::json;
    let app = app();
    let work = scratch();
    let still = work.path().join("still.png");
    let status = Command::new("ffmpeg")
        .args(["-v", "error", "-y", "-i"])
        .arg(root().join(".assets/examples/target-240p.mp4"))
        .args(["-vf", "select=eq(n\\,100)", "-frames:v", "1"])
        .arg(&still)
        .status()
        .unwrap();
    assert!(status.success());
    let source = root().join(".assets/examples/source.jpg");
    let cases = [
        ("swap hyperswap", json!({})),
        (
            "swap inswapper",
            json!({ "face_swapper_model": "inswapper_128_fp16" }),
        ),
        (
            "swap pixel boost 512",
            json!({ "face_swapper_pixel_boost": "512x512" }),
        ),
        (
            "swap + occlusion + region masks",
            json!({ "face_mask_types": ["box", "occlusion", "region"], "face_mask_blur": 0.5, "face_mask_padding": [10, 5, 20, 5] }),
        ),
        (
            "swap with every angle and margin",
            json!({ "face_detector_angles": [0, 90, 180, 270], "face_detector_margin": [10, 20, 30, 40], "face_detector_model": "many" }),
        ),
        (
            "face enhancer",
            json!({ "processors": ["face_enhancer"], "face_enhancer_blend": 60 }),
        ),
        (
            "swap + enhance",
            json!({ "processors": ["face_swapper", "face_enhancer"] }),
        ),
        (
            "frame enhancer",
            json!({ "processors": ["frame_enhancer"], "frame_enhancer_model": "real_esrgan_x2_fp16", "frame_enhancer_blend": 70 }),
        ),
        (
            "frame colorizer",
            json!({ "processors": ["frame_colorizer"], "frame_colorizer_blend": 90 }),
        ),
        (
            "age modifier",
            json!({ "processors": ["age_modifier"], "age_modifier_direction": 30 }),
        ),
        (
            "background remover",
            json!({ "processors": ["background_remover"], "background_remover_fill_color": [10, 200, 30, 255] }),
        ),
        (
            "face editor",
            json!({ "processors": ["face_editor"], "face_editor_mouth_smile": 0.6, "face_editor_head_yaw": 0.8, "face_editor_eye_open_ratio": 0.4 }),
        ),
        (
            "expression restorer",
            json!({ "processors": ["expression_restorer"], "expression_restorer_factor": 50 }),
        ),
        (
            "deep swapper",
            json!({ "processors": ["deep_swapper"], "deep_swapper_morph": 60 }),
        ),
        (
            "face debugger",
            json!({ "processors": ["face_debugger"], "face_debugger_items": ["bounding-box", "face-landmark-5/68", "face-landmark-68", "face-mask"] }),
        ),
    ];
    for (name, mut overrides) in cases {
        overrides
            .as_object_mut()
            .unwrap()
            .insert("execution_thread_count".into(), json!(1));
        let settings = settings(overrides);
        prepared(&app, &settings).await;
        let (app2, sources, still2) = (app.clone(), vec![source.clone()], still.clone());
        let id = run_id(&format!("still-{name}"));
        let out = tokio::task::spawn_blocking(move || {
            let req = RunRequest {
                settings: &settings,
                sources: &sources,
                target: &still2,
                media: Media::Image(ImageFormat::Png),
                run_id: &id,
            };
            pipeline::run(&app2.work, &req, Control::quiet(&CancellationToken::new()))
        })
        .await
        .unwrap();
        match out {
            Ok(out) => {
                if let Ok(dir) = std::env::var("FACEFUSION_TEST_DUMP") {
                    std::fs::create_dir_all(&dir).unwrap();
                    std::fs::copy(
                        app.work.outputs_dir().join(&out),
                        Path::new(&dir).join(format!("{}.png", name.replace([' ', '+'], "-"))),
                    )
                    .unwrap();
                }
                println!(
                    "RESULT {name}: {}",
                    pixels_digest(&app.work.outputs_dir().join(out))
                );
            }
            Err(e) => panic!("{name} failed: {e:#}"),
        }
    }
}

/// The lip syncer follows the voice: a few frames of the clip with the sample audio.
#[tokio::test(flavor = "multi_thread")]
#[ignore = "runs the real models and ffmpeg; needs .assets/models"]
async fn lip_syncer_on_the_clip() {
    use serde_json::json;
    let app = app();
    let sources = vec![
        root().join(".assets/examples/source.jpg"),
        root().join(".assets/examples/source.mp3"),
    ];
    let settings = settings(
        json!({ "processors": ["face_swapper", "lip_syncer"], "trim_frame_start": 20, "trim_frame_end": 80, "execution_thread_count": 2 }),
    );
    timed_with(
        "swap + lip syncer, frames 20-80",
        &app,
        settings,
        sources,
        root().join(".assets/examples/target-240p.mp4"),
    )
    .await;
}

/// More stages than the video memory holds: the models that were used least recently give way and come back when they
/// are needed, a video then goes through a batch of frames at a time, one stage after the other, and the pictures are
/// the same as when everything fits. `FF_LIMIT` (MiB) sets how little memory there is.
#[tokio::test(flavor = "multi_thread")]
#[ignore = "runs the real models and ffmpeg; needs .assets/models"]
async fn a_video_is_the_same_when_the_models_do_not_all_fit() {
    use serde_json::json;
    let _ = tracing_subscriber::fmt()
        .with_env_filter("facefusion=info")
        .try_init();
    let app = app();
    let limit: u64 = std::env::var("FF_LIMIT").map_or(1500, |v| v.parse().unwrap());
    let sources = vec![root().join(".assets/examples/source.jpg")];
    let target = root().join(".assets/examples/target-240p.mp4");
    for tracked in [false, true] {
        let settings = || {
            let mut s = settings(json!({
                "processors": ["face_swapper", "face_enhancer", "frame_enhancer"],
                "frame_enhancer_model": "real_esrgan_x2_fp16",
                "trim_frame_start": 20, "trim_frame_end": 32, "execution_thread_count": 2,
            }));
            if tracked {
                s.selector.tracker_score = facefusion::ranged::Unit::of(0.3);
                s.selector.target_frame_amount = 2;
            }
            s
        };
        app.work.engine.set_memory_limit(0);
        app.readiness.reload_all();
        if !tracked {
            // CoreML runs some models slightly differently the first time a process loads them: not what is measured here
            timed_with("warm-up", &app, settings(), sources.clone(), target.clone()).await;
        }
        let whole = timed_with(
            &format!("everything fits (tracked: {tracked})"),
            &app,
            settings(),
            sources.clone(),
            target.clone(),
        )
        .await;
        app.work.engine.set_memory_limit(limit);
        app.readiness.reload_all(); // load everything again under the limit, as a new server would
        let paged = timed_with(
            &format!("limited to {limit} MiB (tracked: {tracked})"),
            &app,
            settings(),
            sources.clone(),
            target.clone(),
        )
        .await;
        assert_eq!(whole, paged, "tracked: {tracked}");
    }
    app.work.engine.set_memory_limit(0);
}
