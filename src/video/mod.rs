//! Video workflow, streaming instead of staging frames on disk:
//!
//! ```text
//! ffmpeg (decode) ──raw frames──▶ reader ─▶ N workers ─▶ reorder ─▶ ffmpeg (encode) ─▶ audio merge
//! ```
//!
//! Frames are processed in parallel but written strictly in order. Nothing but the final file touches disk.

use crate::{
    audio::VoiceFrames,
    control::Control,
    engine::Engine,
    error::CancellationToken,
    faces::{self, Face},
    ffmpeg::{Args, Process},
    file_name::FileName,
    imgops::{Img, Mask},
    media::Container,
    options::{AudioEncoder, Processor, Size, VideoEncoder, VideoPreset},
    pipeline::{self, FrameJob, RunRequest, Staged},
    processors::Frame,
    registry::Registry,
    settings::{OutputSettings, Settings},
    workspace::Workspace,
};
use anyhow::{Context, Result, anyhow, bail};
use crossbeam_channel::{Receiver, Sender, bounded, never, select, select_biased, unbounded};
use std::{
    collections::BTreeMap,
    io::{Read, Write},
    path::Path,
    process::Stdio,
    sync::OnceLock,
    time::{Duration, Instant},
};

mod window;

use window::{Abort, Ready, Window};

pub use crate::probe::{VideoMeta, probe};

/* ---------------- frame / resolution math ---------------- */

pub fn resolve_extract_frame_number(video_fps: f64, fps: f64, n: u64) -> u64 {
    (n as f64 * fps / video_fps + 0.5).floor() as u64
}

/// `restrict_trim_frame`: missing start → 0, missing end → total, both clamped to the video.
pub fn restrict_trim(total: u64, start: Option<u32>, end: Option<u32>) -> (u64, u64) {
    let clamp = |v: u32| u64::from(v).min(total);
    (start.map_or(0, clamp), end.map_or(total, clamp))
}

pub fn normalize_resolution(w: f64, h: f64) -> Size {
    if w > 0.0 && h > 0.0 {
        Size::new(
            ((w / 2.0).round() * 2.0) as usize,
            ((h / 2.0).round() * 2.0) as usize,
        )
    } else {
        Size::new(0, 0)
    }
}

/// Resolution frames are processed at: never above the source (`restrict_video_resolution`).
pub fn restrict_resolution(video: Size, wanted: Size) -> Size {
    // compared like Python compares the tuples: by width, then by height
    if (video.w, video.h) < (wanted.w, wanted.h) {
        video
    } else {
        wanted
    }
}

/* ---------------- ffmpeg command building ---------------- */

fn lerp(v: f64, a: f64, b: f64) -> f64 {
    a + (v.clamp(0.0, 100.0) / 100.0) * (b - a)
}

/// The encoder's quality option for `quality` (0..=100, higher is better).
#[allow(clippy::enum_glob_use)] // the arms are lists of encoder names
pub fn video_quality_args(encoder: VideoEncoder, quality: u8) -> Args {
    use VideoEncoder::*;
    let q = f64::from(quality);
    let n = |v: f64| v.round() as i64;
    let none = Args::default();
    match encoder {
        Libx264 | Libx264rgb | Libx265 => none.flag("-crf", n(lerp(q, 51.0, 0.0))),
        LibvpxVp9 => none.flag("-crf", n(lerp(q, 63.0, 0.0))),
        H264Nvenc | HevcNvenc => none.flag("-cq", n(lerp(q, 51.0, 0.0))),
        H264Amf | HevcAmf => ["-qp_i", "-qp_p", "-qp_b"]
            .into_iter()
            .fold(none, |args, key| args.flag(key, n(lerp(q, 51.0, 0.0)))),
        H264Qsv | HevcQsv => none.flag("-qp", n(lerp(q, 51.0, 0.0))),
        H264Videotoolbox | HevcVideotoolbox => {
            none.flag("-b:v", format!("{}k", n(lerp(q, 1024.0, 50512.0))))
        }
        Rawvideo => none,
    }
}

/// The encoder's speed preset, for the encoders that have one.
#[allow(clippy::enum_glob_use)] // the arms are lists of encoder names
pub fn video_preset_args(encoder: VideoEncoder, preset: VideoPreset) -> Args {
    use VideoEncoder::*;
    let none = Args::default();
    match encoder {
        Libx264 | Libx264rgb | Libx265 => none.flag("-preset", preset),
        H264Nvenc | HevcNvenc => {
            let p = match preset {
                VideoPreset::Ultrafast => "p1",
                VideoPreset::Superfast => "p2",
                VideoPreset::Veryfast => "p3",
                VideoPreset::Faster | VideoPreset::Fast => "p4",
                VideoPreset::Medium => "p5",
                VideoPreset::Slow => "p6",
                VideoPreset::Slower | VideoPreset::Veryslow => "p7",
            };
            none.flag("-preset", p)
        }
        _ => none,
    }
}

pub fn audio_quality_args(encoder: AudioEncoder, quality: u8) -> Args {
    let q = f64::from(quality);
    let none = Args::default();
    match encoder {
        AudioEncoder::Aac => none.flag("-q:a", format!("{:.1}", lerp(q, 0.1, 2.0))),
        AudioEncoder::Libmp3lame => none.flag("-q:a", lerp(q, 9.0, 0.0).round() as i64),
        AudioEncoder::Libopus => {
            none.flag("-b:a", format!("{}k", lerp(q, 64.0, 256.0).round() as i64))
        }
        AudioEncoder::Libvorbis => none.flag("-q:a", format!("{:.1}", lerp(q, -1.0, 10.0))),
        AudioEncoder::Flac | AudioEncoder::PcmS16le | AudioEncoder::PcmS32le => none,
    }
}

fn pixel_format(encoder: VideoEncoder) -> &'static str {
    match encoder {
        VideoEncoder::Rawvideo => "rgb24",
        VideoEncoder::LibvpxVp9 => "yuva420p",
        _ => "yuv420p",
    }
}

/// Read one frame at `frame` as RGB, scaled to `size`.
pub fn read_frame(path: &Path, meta: &VideoMeta, frame: u64, size: Size) -> Result<Img> {
    let args = Args::quiet()
        .seek(frame as f64 / meta.fps)
        .input(path)
        .flag("-frames:v", 1)
        .flag("-vf", decode_filter(meta, None, size))
        .flag("-pix_fmt", "rgb24")
        .flag("-f", "rawvideo")
        .arg("-");
    let (pixels, done) = args.spawn(Stdio::null(), Stdio::piped())?.output()?;
    let expected = size.w * size.h * 3;
    if pixels.len() < expected {
        bail!("could not read frame {frame}: {}", done.stderr.trim());
    }
    Ok(bytes_to_img(&pixels[..expected], size))
}

fn decode_filter(meta: &VideoMeta, fps: Option<f64>, size: Size) -> String {
    let mut chain = Vec::new();
    if let Some(fps) = fps {
        chain.push(format!("fps={fps}"));
    }
    if meta.hdr {
        chain.push("scale=out_primaries=bt709:out_transfer=bt709:intent=perceptual".into());
    }
    chain.push(format!("scale={}:{}", size.w, size.h));
    chain.join(",")
}

/// Full-size frames whose absolute number is a multiple of `step`, inside `[start, end)`, in order.
/// `visit(frame_number, frame)` returns `true` to stop early. One ffmpeg process does the sampling, so a long clip
/// costs one decode pass instead of a seek per sample.
pub fn for_each_sampled_frame(
    path: &Path,
    meta: &VideoMeta,
    (start, end): (u64, u64),
    step: u64,
    cancel: &CancellationToken,
    mut visit: impl FnMut(u64, Img) -> Result<bool>,
) -> Result<()> {
    let step = step.max(1);
    let first = start.div_ceil(step) * step;
    if first >= end {
        return Ok(());
    }
    let expected = (end - 1 - first) / step + 1;
    let size = meta.size();
    // `n` counts decoded frames from the seek point, so the absolute number is `start + n`
    let select = format!(
        "select=lt(n\\,{})*not(mod(n+{start}\\,{step}))",
        end - start
    );
    let args = Args::quiet()
        .seek(start as f64 / meta.fps)
        .input(path)
        .flag(
            "-vf",
            format!("{select},{}", decode_filter(meta, None, size)),
        )
        .flag("-fps_mode", "passthrough")
        .flag("-pix_fmt", "rgb24")
        .flag("-f", "rawvideo")
        .arg("-");
    let mut child = args.spawn(Stdio::null(), Stdio::piped())?;
    let mut out = child.stdout()?;
    let mut buf = vec![0u8; size.w * size.h * 3];
    let mut result = Ok(());
    for k in 0..expected {
        if cancel.is_cancelled() || out.read_exact(&mut buf).is_err() {
            break; // cancelled, or the video ended early (frames that cannot be read are skipped)
        }
        match visit(first + k * step, bytes_to_img(&buf, size)) {
            Ok(true) => break,
            Ok(false) => {}
            Err(e) => {
                result = Err(e);
                break;
            }
        }
    }
    result // dropping `child` stops ffmpeg, which may still be decoding the rest of the clip
}

/// RGB bytes, row by row, as an image of `size`.
pub fn bytes_to_img(bytes: &[u8], size: Size) -> Img {
    debug_assert_eq!(bytes.len(), size.w * size.h * 3);
    Img {
        w: size.w,
        h: size.h,
        data: bytes.iter().map(|b| f32::from(*b)).collect(),
    }
}

pub fn img_to_bytes(img: &Img) -> Vec<u8> {
    img.data
        .iter()
        .map(|v| v.round().clamp(0.0, 255.0) as u8)
        .collect()
}

/// Interleave RGB and a 0..1 mask into `rgba` bytes; the mask is scaled to the frame when the sizes differ.
pub fn img_to_rgba_bytes(img: &Img, mask: &Mask) -> Vec<u8> {
    let mask = if (mask.w, mask.h) == (img.w, img.h) {
        mask.clone()
    } else {
        mask.resize(img.w, img.h)
    };
    let mut out = Vec::with_capacity(img.w * img.h * 4);
    for (px, a) in img.data.as_chunks::<3>().0.iter().zip(&mask.data) {
        out.extend(px.iter().map(|v| v.round().clamp(0.0, 255.0) as u8));
        out.push((a * 255.0).round().clamp(0.0, 255.0) as u8);
    }
    out
}

/* ---------------- the workflow ---------------- */

struct Plan {
    trim: (u64, u64),
    out_fps: f64,
    proc_res: Size,
    out_res: Size,
    frames: u64,
}

fn plan(meta: &VideoMeta, output: &OutputSettings) -> Result<Plan> {
    let trim = restrict_trim(meta.frames, output.trim_start, output.trim_end);
    let out_fps = output
        .video_fps
        .map(f64::from)
        .filter(|f| *f > 0.0)
        .unwrap_or(meta.fps);
    let out_res = normalize_resolution(
        meta.width as f64 * f64::from(output.video_scale.get()),
        meta.height as f64 * f64::from(output.video_scale.get()),
    );
    let proc_res = restrict_resolution(meta.size(), out_res);
    // restrict_video_fps: never invent frames beyond the source rate
    let temp_fps = out_fps.min(meta.fps);
    let frames = resolve_extract_frame_number(meta.fps, temp_fps, trim.1)
        .saturating_sub(resolve_extract_frame_number(meta.fps, temp_fps, trim.0));
    if frames == 0 || out_res.w == 0 {
        bail!("nothing to process: the trimmed range is empty");
    }
    Ok(Plan {
        trim,
        out_fps: temp_fps,
        proc_res,
        out_res,
        frames,
    })
}

fn format_eta(seconds: f64) -> String {
    let s = seconds.max(0.0) as u64;
    if s >= 3600 {
        format!("{}h{:02}m", s / 3600, (s % 3600) / 60)
    } else if s >= 60 {
        format!("{}m{:02}s", s / 60, s % 60)
    } else {
        format!("{s}s")
    }
}

/// What rendering a video needs besides the pipeline itself: the plan and the things every frame is processed with.
#[derive(Clone, Copy)]
struct Render<'a> {
    settings: &'a Settings,
    meta: &'a VideoMeta,
    plan: &'a Plan,
    target: &'a Path,
    source: &'a pipeline::Source,
    /// Faces of the reference frame, for the "reference" face selector.
    reference: Option<&'a [Face]>,
    /// The faces the picked target faces stand for.
    targets: &'a [Vec<Face>],
    /// One mel frame per output frame (lip syncer).
    voice: Option<&'a VoiceFrames>,
    /// An audio source that replaces the target's own soundtrack.
    audio: Option<&'a Path>,
}

pub fn run(
    ws: &Workspace,
    request: &RunRequest,
    container: Container,
    control: Control,
) -> Result<FileName> {
    let RunRequest {
        settings: s,
        sources,
        target,
        run_id,
        ..
    } = *request;
    let (images, audio_path) = pipeline::sources_for(s, sources)?;
    let engine = &ws.engine;

    control.progress(0.01, "reading video");
    let meta = probe(target)?;
    let plan = plan(&meta, &s.output)?;

    control.progress(0.015, "analysing content");
    let blocked = control.remap(
        |p, _| {
            (
                0.015 + 0.03 * p,
                format!("analysing content · {:.0}%", p * 100.0),
            )
        },
        |part| crate::content_analyser::analyse_video(ws, target, &meta, plan.trim, part),
    )?;
    if blocked {
        return Err(crate::error::Blocked.into());
    }

    control.progress(0.045, "finding source face");
    let source = pipeline::find_source(engine, s, &images, control.token())?;

    // The reference faces (to follow one face, or to keep each face with its source face) come from one chosen frame
    // of the video.
    let reference: Option<Vec<Face>> = if s.needs_reference_frame(source.identities.len()) {
        let n = u64::from(s.selector.reference_frame_number).min(meta.frames.saturating_sub(1));
        control.progress(0.04, "finding reference face");
        let frame = read_frame(target, &meta, n, plan.proc_res)?;
        Some(faces::detect_faces(
            engine,
            &frame,
            &s.detector,
            s.needs_classifier(),
        )?)
    } else {
        None
    };

    // the target faces the user picked, found again in the frames they were picked in
    let picks = if s.needs_faces() {
        &s.source.targets[..]
    } else {
        &[]
    };
    let targets = if picks.is_empty() {
        Vec::new()
    } else {
        control.progress(0.04, "finding target faces");
        pipeline::resolve_targets(picks, |n| {
            let frame = read_frame(
                target,
                &meta,
                n.min(meta.frames.saturating_sub(1)),
                plan.proc_res,
            )?;
            let found = faces::detect_faces(engine, &frame, &s.detector, s.needs_classifier())?;
            Ok((found.into(), plan.proc_res))
        })?
    };

    let ext = container.extension();
    std::fs::create_dir_all(ws.outputs_dir())?;
    let temp_path = ws.outputs_dir().join(format!("{run_id}.video.{ext}"));
    let out_id: FileName = format!("{run_id}.{ext}")
        .parse()
        .context("the output name")?;
    let out_path = ws.outputs_dir().join(&out_id);

    // The lip syncer is driven by the vocal track of the audio source, one mel frame per output frame.
    let voice = match (&audio_path, s.has(Processor::LipSyncer)) {
        (Some(path), true) => {
            control.progress(0.05, "extracting voice");
            Some(crate::audio::cached_voice_frames(
                ws,
                path,
                plan.out_fps,
                &s.voice_extractor_model,
                control.token(),
            )?)
        }
        _ => None,
    };

    let render = Render {
        settings: s,
        meta: &meta,
        plan: &plan,
        target,
        source: &source,
        reference: reference.as_deref(),
        targets: &targets,
        voice: voice.as_deref(),
        audio: audio_path.as_deref(),
    };
    let result = process_stream(ws, &render, &temp_path, container, control);
    if let Err(e) = result {
        let _ = std::fs::remove_file(&temp_path);
        return Err(e);
    }

    control.progress(0.98, "adding audio");
    let audio = restore_audio(&render, &temp_path, &out_path, container);
    let _ = std::fs::remove_file(&temp_path);
    audio?;
    control.check()?;
    Ok(out_id)
}

/// One frame's bytes on their way between two threads (`index` is its place in the output).
struct Chunk {
    index: u64,
    bytes: Vec<u8>,
}

/// What the threads of one video run share.
///
/// Every thread blocks on a channel and none ever polls (the user's cancel token apart, see `write_frames`):
///
/// ```text
/// reader ─ raw ─▶ workers ─ done ─▶ writer      (a worker may also take `ready` frames from the tracker)
/// reader ◀─ credit ─ writer                      (at most `in_flight` frames between the reader and the writer)
/// ```
///
/// A thread shuts down when its input channel closes or when `abort` is signalled.
struct Stream<'a> {
    engine: &'a Engine,
    registry: &'a Registry,
    render: &'a Render<'a>,
    abort: Abort,
    /// The face tracker's look-ahead (radius 0 without a tracker).
    window: Window,
    /// The first error any thread hit; it ends the run.
    failure: OnceLock<anyhow::Error>,
    /// Faces are detected ahead of rendering, so a frame can use the detections of its neighbours.
    tracked: bool,
    /// The encoder can store transparency, so frames carry an alpha channel.
    alpha: bool,
    /// Parallel frames (`execution_thread_count`).
    threads: usize,
    /// Set when the models do not all fit in video memory: frames are then rendered this many at a time, each stage
    /// over all of them before the next, see [`Stream::work_paged`].
    paged: Option<usize>,
}

impl Stream<'_> {
    fn fail(&self, error: anyhow::Error) {
        let _ = self.failure.set(error);
        self.abort.trigger();
    }

    fn to_img(&self, bytes: &[u8]) -> Img {
        bytes_to_img(bytes, self.render.plan.proc_res)
    }

    fn detect(&self, img: &Img) -> Result<Vec<Face>> {
        faces::detect_faces(
            self.engine,
            img,
            &self.render.settings.detector,
            self.render.settings.needs_classifier(),
        )
    }

    /// What rendering frame `index` (`orig`, with the `detected` faces) needs besides the picture.
    fn job<'f>(&'f self, index: u64, orig: &'f Img, detected: Vec<Face>) -> FrameJob<'f> {
        let Render {
            settings,
            source,
            reference,
            targets,
            voice,
            ..
        } = *self.render;
        let voice = voice
            .and_then(|v| v.get(index as usize))
            .filter(|f| f.iter().any(|x| *x != 0.0));
        FrameJob {
            settings,
            source,
            orig,
            detected,
            reference,
            targets,
            voice,
        }
    }

    /// The picture a frame starts as: itself, and fully opaque.
    fn start(&self, img: &Img) -> Frame {
        let Size { w, h } = self.render.plan.proc_res;
        let mut mask = Mask::new(w, h);
        mask.data.fill(1.0);
        Frame {
            img: img.clone(),
            mask,
        }
    }

    /// A rendered frame brought to output size, as the bytes the encoder takes.
    fn output(&self, out: Frame) -> Vec<u8> {
        let Size { w: out_w, h: out_h } = self.render.plan.out_res;
        let img = if (out.img.w, out.img.h) == (out_w, out_h) {
            out.img
        } else {
            out.img.resize(out_w, out_h)
        };
        // transparency (background remover) survives only in encoders that can store it
        if self.alpha {
            img_to_rgba_bytes(&img, &out.mask)
        } else {
            img_to_bytes(&img)
        }
    }

    /// One frame: render it with the faces found in it, and bring it to output size.
    fn render_frame(&self, index: u64, img: Img, detected: Vec<Face>) -> Result<Vec<u8>> {
        let work = self.start(&img);
        let out = pipeline::process_frame(
            self.engine,
            self.registry,
            self.job(index, &img, detected),
            work,
            Control::quiet(&self.abort.token),
        )?;
        Ok(self.output(out))
    }

    /// Detect on the spot, then render.
    fn render_untracked(&self, raw: &Chunk) -> Result<Vec<u8>> {
        let img = self.to_img(&raw.bytes);
        let detected = if self.render.settings.needs_faces() {
            self.detect(&img)?
        } else {
            vec![]
        };
        self.render_frame(raw.index, img, detected)
    }

    /// The tracker already detected the frames around this one.
    fn render_tracked(&self, ready: &Ready) -> Result<Vec<u8>> {
        let frames: Vec<&[Face]> = ready.frames.iter().map(|f| &**f).collect();
        let detected =
            faces::track_faces(&frames, self.render.settings.selector.tracker_score.get());
        self.render_frame(ready.index, self.to_img(&ready.bytes), detected)
    }

    /// Render `frames` (each with the faces found in it) together: stage one over all of them, then stage two, and
    /// so on. A model is then loaded once for the whole batch instead of once for every frame.
    fn render_batch(&self, frames: Vec<(Chunk, Vec<Face>)>) -> Result<Vec<Chunk>> {
        let (chunks, found): (Vec<Chunk>, Vec<Vec<Face>>) = frames.into_iter().unzip();
        let origs: Vec<Img> = chunks.iter().map(|c| self.to_img(&c.bytes)).collect();
        let mut staged: Vec<Staged<'_>> = chunks
            .iter()
            .zip(&origs)
            .zip(found)
            .map(|((chunk, orig), found)| {
                Staged::new(self.job(chunk.index, orig, found), self.start(orig))
            })
            .collect();
        for stage in 0..staged.first().map_or(0, Staged::stages) {
            par_each(&mut staged, self.threads, |frame| {
                frame.run_stage(self.engine, self.registry, stage, &self.abort.token)
            })?;
        }
        Ok(chunks
            .iter()
            .zip(staged)
            .map(|(chunk, staged)| Chunk {
                index: chunk.index,
                bytes: self.output(staged.frame),
            })
            .collect())
    }

    /// What a worker does when the models do not all fit in video memory, `batch` frames at a time: find the faces in
    /// them, then run each processor over all of them before the next, so that the models take turns once per batch
    /// instead of once per frame. (The frames are processed by `threads` threads at each step, there is one of this.)
    fn work_paged(
        &self,
        raw: &Receiver<Chunk>,
        ready: &Receiver<Ready>,
        done: &Sender<Chunk>,
        batch: usize,
    ) {
        if let Err(e) = self.paged_rounds(raw, ready, done, batch) {
            self.fail(e);
        }
    }

    fn paged_rounds(
        &self,
        raw: &Receiver<Chunk>,
        ready: &Receiver<Ready>,
        done: &Sender<Chunk>,
        batch: usize,
    ) -> Result<()> {
        let mut decoding = true;
        while decoding {
            let mut fresh: Vec<(Chunk, Vec<Face>)> = Vec::with_capacity(batch);
            while fresh.len() < batch {
                select! {
                    recv(raw) -> chunk => {
                        let Ok(chunk) = chunk else {
                            decoding = false;
                            break;
                        };
                        fresh.push((chunk, Vec::new()));
                    },
                    recv(self.abort.signal) -> _ => return Ok(()),
                }
            }
            if self.render.settings.needs_faces() {
                par_each(&mut fresh, self.threads, |(chunk, found)| {
                    *found = self.detect(&self.to_img(&chunk.bytes))?;
                    Ok(())
                })?;
            }
            let renderable = if self.tracked {
                // a frame waits for the detections of the ones after it; once the decoder is done, for the last ones
                for (chunk, found) in fresh {
                    self.window.insert(chunk.index, chunk.bytes, found);
                }
                let mut released = Vec::new();
                loop {
                    let next = if decoding {
                        ready.try_recv().ok()
                    } else {
                        select! {
                            recv(ready) -> next => next.ok(),
                            recv(self.abort.signal) -> _ => return Ok(()),
                        }
                    };
                    match next {
                        Some(next) => released.push(next),
                        None => break,
                    }
                }
                let score = self.render.settings.selector.tracker_score.get();
                released
                    .into_iter()
                    .map(|frame| {
                        let around: Vec<&[Face]> = frame.frames.iter().map(|f| &**f).collect();
                        let found = faces::track_faces(&around, score);
                        (
                            Chunk {
                                index: frame.index,
                                bytes: frame.bytes,
                            },
                            found,
                        )
                    })
                    .collect()
            } else {
                fresh
            };
            for chunk in self.render_batch(renderable)? {
                if done.send(chunk).is_err() {
                    return Ok(());
                }
            }
        }
        Ok(())
    }

    /// decoder → workers
    fn read_frames(&self, mut decoder: impl Read, raw: Sender<Chunk>, credit: &Receiver<()>) {
        let Size { w, h } = self.render.plan.proc_res;
        for index in 0..self.render.plan.frames {
            select! {
                recv(credit) -> credit => if credit.is_err() { break },
                recv(self.abort.signal) -> _ => break,
            }
            let mut bytes = vec![0u8; w * h * 3];
            if decoder.read_exact(&mut bytes).is_err() {
                self.window.set_total(index); // the video ended early; the writer reports how many frames arrived
                break;
            }
            select! {
                send(raw, Chunk { index, bytes }) -> sent => if sent.is_err() { break },
                recv(self.abort.signal) -> _ => break,
            }
        }
    }

    /// Frames in, rendered frames out. With the face tracker a frame can only be rendered once the frames after it
    /// have been detected, so a worker alternates between detecting new frames and rendering the ones that became
    /// ready (those first). Without it, every frame is detected and rendered at once.
    fn work(&self, raw: &Receiver<Chunk>, ready: &Receiver<Ready>, done: &Sender<Chunk>) {
        let mut raw = raw.clone();
        loop {
            let next = select_biased! {
                recv(self.abort.signal) -> _ => break,
                recv(ready) -> ready => match ready {
                    Ok(ready) => Next::Render(ready),
                    Err(_) => break, // everything has been released
                },
                recv(raw) -> raw => match raw {
                    Ok(raw) => Next::Detect(raw),
                    Err(_) => Next::NoMoreFrames,
                },
            };
            let rendered = match next {
                // keep waiting for the frames the tracker still has to release (without a tracker there are none)
                Next::NoMoreFrames if self.tracked => {
                    raw = never();
                    continue;
                }
                Next::NoMoreFrames => break,
                Next::Render(ready) => self.render_tracked(&ready).map(|bytes| {
                    Some(Chunk {
                        index: ready.index,
                        bytes,
                    })
                }),
                Next::Detect(raw) if self.tracked => {
                    self.detect(&self.to_img(&raw.bytes)).map(|found| {
                        self.window.insert(raw.index, raw.bytes, found);
                        None
                    })
                }
                Next::Detect(raw) => self.render_untracked(&raw).map(|bytes| {
                    Some(Chunk {
                        index: raw.index,
                        bytes,
                    })
                }),
            };
            match rendered {
                Ok(Some(chunk)) => {
                    if done.send(chunk).is_err() {
                        break;
                    }
                }
                Ok(None) => {}
                Err(e) => {
                    self.fail(e);
                    break;
                }
            }
        }
    }

    /// Restore the order, feed the encoder and report progress. Returns how many frames went in.
    fn write_frames(
        &self,
        mut encoder: impl Write,
        done: &Receiver<Chunk>,
        credit: &Sender<()>,
        control: Control,
    ) -> u64 {
        let total = self.render.plan.frames;
        let started = Instant::now();
        let mut pending: BTreeMap<u64, Vec<u8>> = BTreeMap::new();
        let mut next = 0u64;
        let mut reported: Option<Instant> = None;
        'writing: while next < total {
            select! {
                recv(done) -> chunk => match chunk {
                    Ok(chunk) => { pending.insert(chunk.index, chunk.bytes); }
                    Err(_) => break, // every worker has stopped
                },
                recv(self.abort.signal) -> _ => break,
                // The user's token can only be polled, so this is the one place that looks at it.
                default(Duration::from_millis(100)) => {
                    if control.is_cancelled() {
                        self.abort.trigger();
                        break;
                    }
                    continue;
                }
            }
            while let Some(bytes) = pending.remove(&next) {
                if encoder.write_all(&bytes).is_err() {
                    self.fail(anyhow!("the video encoder stopped unexpectedly"));
                    break 'writing;
                }
                next += 1;
                let _ = credit.try_send(());
                // a few times a second is plenty for a progress bar, and every report is a message to every browser
                if next == total
                    || reported.is_none_or(|at| at.elapsed() >= Duration::from_millis(100))
                {
                    reported = Some(Instant::now());
                    let elapsed = started.elapsed().as_secs_f64().max(1e-3);
                    let rate = next as f64 / elapsed;
                    let eta = (total - next) as f64 / rate.max(1e-3);
                    control.progress(
                        0.05 + 0.9 * next as f32 / total as f32,
                        &format!(
                            "frame {next}/{total} · {rate:.1} fps · {} left",
                            format_eta(eta)
                        ),
                    );
                }
            }
        }
        next
    }
}

/// Run `f` over `items` on up to `threads` threads, each taking a share of them in order. The first error is returned
/// (after the others have finished their shares).
fn par_each<T: Send>(
    items: &mut [T],
    threads: usize,
    f: impl Fn(&mut T) -> Result<()> + Sync,
) -> Result<()> {
    let share = items.len().div_ceil(threads.max(1)).max(1);
    std::thread::scope(|scope| {
        let handles: Vec<_> = items
            .chunks_mut(share)
            .map(|part| scope.spawn(|| part.iter_mut().try_for_each(&f)))
            .collect();
        let mut result = Ok(());
        for handle in handles {
            let outcome = handle
                .join()
                .unwrap_or_else(|_| Err(anyhow!("a worker thread panicked")));
            result = result.and(outcome);
        }
        result
    })
}

/// How many frames to render together when the models take turns (see [`Stream::work_paged`]): as many as fit in about
/// a gigabyte of memory, counting the picture twice as floats, its mask and its bytes, and sixteen times as much with
/// the frame enhancer (which makes the picture up to four times as large each way). At least one for each thread, which
/// is as many as the streaming workers hold.
fn paged_batch(size: Size, threads: usize, enhances: bool) -> usize {
    const MEMORY: usize = 1 << 30;
    let per_pixel = 32 * if enhances { 16 } else { 1 };
    (MEMORY / (size.w * size.h * per_pixel).max(1)).clamp(threads.max(2), 48)
}

/// What a worker does next.
enum Next {
    /// A frame whose neighbours have all been detected.
    Render(Ready),
    /// A frame fresh from the decoder.
    Detect(Chunk),
    /// The decoder is finished.
    NoMoreFrames,
}

/// ffmpeg turning the target (trimmed, scaled and resampled) into raw RGB frames on its stdout.
fn start_decoder(render: &Render) -> Result<Process> {
    let Render {
        meta, plan, target, ..
    } = *render;
    Args::quiet()
        .seek(plan.trim.0 as f64 / meta.fps)
        .input(target)
        .flag(
            "-vf",
            decode_filter(meta, Some(plan.out_fps), plan.proc_res),
        )
        .flag("-fps_mode", "passthrough")
        .flag("-frames:v", plan.frames)
        .flag("-pix_fmt", "rgb24")
        .flag("-f", "rawvideo")
        .arg("-")
        .spawn(Stdio::null(), Stdio::piped())
}

/// ffmpeg encoding raw frames from its stdin into `temp_path`.
fn start_encoder(
    render: &Render,
    encoder: VideoEncoder,
    container: Container,
    temp_path: &Path,
) -> Result<Process> {
    let Render { settings, plan, .. } = *render;
    let Size { w: ow, h: oh } = plan.out_res;
    Args::quiet()
        .arg("-y")
        .flag("-f", "rawvideo")
        .flag("-pix_fmt", if encoder.keeps_alpha() { "rgba" } else { "rgb24" })
        .flag("-s", format!("{ow}x{oh}"))
        .flag("-r", plan.out_fps)
        .flag("-i", "pipe:0")
        .flag("-vf", "scale=out_color_matrix=bt709:out_range=tv,setparams=colorspace=bt709:color_primaries=bt709:color_trc=bt709")
        .flag("-c:v", encoder)
        .flag("-threads", 16)
        .when(container.is_mp4_family() && encoder.is_hevc(), |a| a.flag("-tag:v", "hvc1"))
        .join(video_quality_args(encoder, settings.output.video_quality.get()))
        .join(video_preset_args(encoder, settings.output.video_preset))
        .flag("-r", plan.out_fps)
        .flag("-pix_fmt", pixel_format(encoder))
        .output(temp_path)
        .spawn(Stdio::piped(), Stdio::null())
}

fn process_stream(
    ws: &Workspace,
    render: &Render,
    temp_path: &Path,
    container: Container,
    control: Control,
) -> Result<()> {
    let Render {
        settings: s, plan, ..
    } = *render;
    let encoder = container.video_encoder(s.output.video_encoder);

    // Both are guards: whichever way this function ends, neither ffmpeg outlives it.
    let mut decoder = start_decoder(render)?;
    let mut encoder_proc = start_encoder(render, encoder, container, temp_path)?;
    let dec_out = decoder.stdout()?;
    let mut enc_in = encoder_proc.stdin()?;

    let threads = s.execution_thread_count.clamp(1, 32);
    // the face tracker looks `target_frame_amount` frames ahead, so the reader must be able to run that far ahead of the writer
    let tracked = s.needs_faces()
        && s.selector.tracker_score.get() > 0.0
        && s.selector.target_frame_amount > 0;
    let radius = if tracked {
        u64::from(s.selector.target_frame_amount)
    } else {
        0
    };
    // When the models of this run do not all fit in video memory, loading them one frame at a time would load them over
    // and over: frames then go through in batches, one stage at a time (see `Stream::work_paged`).
    let paged = ws
        .engine
        .is_paged_out(&s.job_units())
        .then(|| paged_batch(plan.proc_res, threads, s.has(Processor::FrameEnhancer)));
    if let Some(batch) = paged {
        tracing::info!(
            "video: the models do not all fit in video memory, so frames go through {batch} at a time, one processor after the other"
        );
    }
    let in_flight = match paged {
        Some(batch) => batch * 2 + radius as usize,
        None => threads * 3 + radius as usize,
    };
    let (window, ready) = Window::new(radius, plan.frames);
    let stream = Stream {
        engine: &ws.engine,
        registry: &ws.registry,
        render,
        abort: Abort::new(control.token()),
        window,
        failure: OnceLock::new(),
        tracked,
        alpha: encoder.keeps_alpha(),
        threads,
        paged,
    };
    let ready = if tracked { ready } else { never() };

    let (raw_tx, raw_rx) = bounded::<Chunk>(threads);
    let (done_tx, done_rx) = unbounded::<Chunk>();
    let (credit_tx, credit_rx) = bounded::<()>(in_flight);
    for _ in 0..in_flight {
        let _ = credit_tx.send(());
    }

    let started = Instant::now();
    std::thread::scope(|scope| {
        let stream = &stream;
        scope.spawn(|| stream.read_frames(dec_out, raw_tx, &credit_rx));
        for _ in 0..if paged.is_some() { 1 } else { threads } {
            let (raw, ready, done) = (raw_rx.clone(), ready.clone(), done_tx.clone());
            scope.spawn(move || match stream.paged {
                Some(batch) => stream.work_paged(&raw, &ready, &done, batch),
                None => stream.work(&raw, &ready, &done),
            });
        }
        drop((raw_rx, done_tx)); // so that the channels close when the threads holding them end

        let written = stream.write_frames(&mut enc_in, &done_rx, &credit_tx, control);
        if written < plan.frames && !stream.abort.is_set() {
            stream.fail(anyhow!(
                "the video ended after {written} of {} frames",
                plan.frames
            ));
        }
        stream.abort.trigger(); // release the reader and workers
        decoder.kill(); // the reader may be blocked reading it
    });

    drop(enc_in); // the encoder ends when its input does
    let encoded = encoder_proc.finish()?;
    control.check()?;
    if let Some(e) = stream.failure.into_inner() {
        return Err(e);
    }
    tracing::info!(
        "video: {} frames in {:.1}s ({:.1} fps, {threads} threads)",
        plan.frames,
        started.elapsed().as_secs_f64(),
        plan.frames as f64 / started.elapsed().as_secs_f64()
    );
    if !encoded.success {
        bail!("encoding failed: {}", encoded.stderr.trim());
    }
    Ok(())
}

/// Put the original (trimmed) audio back, or keep the silent video when there is none / volume is 0.
fn restore_audio(render: &Render, temp: &Path, out: &Path, container: Container) -> Result<()> {
    let Render {
        settings: s,
        meta,
        plan,
        target,
        audio: source_audio,
        ..
    } = *render;
    if s.output.audio_volume.get() == 0 || (!meta.has_audio && source_audio.is_none()) {
        crate::fsutil::move_file(temp, out)?;
        return Ok(());
    }
    let audio_encoder = container.audio_encoder(s.output.audio_encoder);
    let temp_duration = probe(temp).map_or(plan.frames as f64 / plan.out_fps, |m| m.duration);
    let volume = format!("volume={}", f64::from(s.output.audio_volume.get()) / 100.0);
    let args = Args::quiet().arg("-y").input(temp);
    let args = match source_audio {
        // the audio source replaces the target's own soundtrack (`replace_audio`)
        Some(audio) => args.input(audio),
        None => args
            .flag("-ss", format!("{:.6}", plan.trim.0 as f64 / meta.fps))
            .flag("-to", format!("{:.6}", plan.trim.1 as f64 / meta.fps))
            .input(target),
    };
    let args = args
        .flag("-c:v", "copy")
        .flag("-c:a", audio_encoder)
        .join(audio_quality_args(
            audio_encoder,
            s.output.audio_quality.get(),
        ))
        .flag("-filter:a", volume)
        .flag("-map", "0:v:0")
        .flag("-map", "1:a:0")
        .flag("-t", format!("{temp_duration:.6}"))
        .when(container.is_mp4_family(), |a| {
            a.flag("-movflags", "+faststart")
        })
        .output(out);
    let output = args.run()?;
    if !output.status.success() {
        // Warn and keep the silent video rather than failing a finished render.
        tracing::warn!(
            "restoring audio failed: {}",
            String::from_utf8_lossy(&output.stderr).trim()
        );
        crate::fsutil::move_file(temp, out)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_vp9_keeps_alpha_and_rgba_is_interleaved() {
        assert!(
            VideoEncoder::LibvpxVp9.keeps_alpha()
                && !VideoEncoder::Libx264.keeps_alpha()
                && !VideoEncoder::Rawvideo.keeps_alpha()
        );
        let mut img = Img::new(2, 1);
        img.data
            .copy_from_slice(&[10.0, 20.0, 30.0, 40.4, 50.6, 300.0]);
        let mut mask = Mask::new(2, 1);
        mask.data.copy_from_slice(&[1.0, 0.5]);
        assert_eq!(
            img_to_rgba_bytes(&img, &mask),
            [10, 20, 30, 255, 40, 51, 255, 128]
        );
        // a mask of another size is scaled to the frame
        let mut small = Mask::new(1, 1);
        small.data[0] = 0.0;
        assert_eq!(
            img_to_rgba_bytes(&img, &small),
            [10, 20, 30, 0, 40, 51, 255, 0]
        );
    }

    #[test]
    fn every_item_is_visited_once_whatever_the_thread_count() {
        for threads in [1, 3, 8, 100] {
            let mut items: Vec<u32> = (0..10).collect();
            par_each(&mut items, threads, |n| {
                *n += 100;
                Ok(())
            })
            .unwrap();
            assert_eq!(items, (100..110).collect::<Vec<u32>>(), "{threads} threads");
        }
        par_each(&mut Vec::<u32>::new(), 4, |_| Ok(())).unwrap();
    }

    #[test]
    fn a_failing_item_fails_the_whole_batch() {
        let mut items: Vec<u32> = (0..10).collect();
        let result = par_each(&mut items, 4, |n| {
            anyhow::ensure!(*n != 7, "seven");
            Ok(())
        });
        assert_eq!(result.unwrap_err().to_string(), "seven");
    }

    #[test]
    fn a_batch_holds_what_a_gigabyte_allows_and_at_least_one_frame_per_thread() {
        assert_eq!(
            paged_batch(Size::new(320, 240), 2, false),
            48,
            "small frames: the most there is"
        );
        assert_eq!(paged_batch(Size::new(1920, 1080), 4, false), 16);
        assert_eq!(
            paged_batch(Size::new(1920, 1080), 4, true),
            4,
            "the frame enhancer makes them larger"
        );
        assert_eq!(
            paged_batch(Size::new(7680, 4320), 6, true),
            6,
            "never fewer than the threads"
        );
        assert_eq!(paged_batch(Size::new(7680, 4320), 1, false), 2);
    }

    #[test]
    fn trim_semantics() {
        assert_eq!(restrict_trim(100, None, None), (0, 100));
        assert_eq!(restrict_trim(100, Some(10), None), (10, 100));
        assert_eq!(restrict_trim(100, None, Some(40)), (0, 40));
        assert_eq!(restrict_trim(100, Some(500), Some(900)), (100, 100));
    }

    #[test]
    fn frame_number_resampling() {
        assert_eq!(resolve_extract_frame_number(30.0, 30.0, 17), 17);
        assert_eq!(resolve_extract_frame_number(60.0, 30.0, 100), 50);
        assert_eq!(resolve_extract_frame_number(25.0, 30.0, 25), 30);
    }

    #[test]
    fn resolution_is_even_and_restricted() {
        assert_eq!(normalize_resolution(1921.0, 1081.0), Size::new(1922, 1082));
        assert_eq!(
            restrict_resolution(Size::new(1920, 1080), Size::new(3840, 2160)),
            Size::new(1920, 1080)
        );
        assert_eq!(
            restrict_resolution(Size::new(1920, 1080), Size::new(960, 540)),
            Size::new(960, 540)
        );
    }

    #[test]
    fn encoder_arguments() {
        assert_eq!(
            video_quality_args(VideoEncoder::Libx264, 80).as_slice(),
            ["-crf", "10"]
        );
        assert_eq!(
            video_quality_args(VideoEncoder::Libx264, 100).as_slice(),
            ["-crf", "0"]
        );
        assert_eq!(
            video_quality_args(VideoEncoder::LibvpxVp9, 0).as_slice(),
            ["-crf", "63"]
        );
        assert_eq!(
            video_preset_args(VideoEncoder::Libx264, VideoPreset::Veryfast).as_slice(),
            ["-preset", "veryfast"]
        );
        assert_eq!(
            audio_quality_args(AudioEncoder::Libopus, 100).as_slice(),
            ["-b:a", "256k"]
        );
    }
}
