//! Progressive preview. One request streams several results, each better (and slower) than the last:
//!
//! 1. **fake**  – the source face squashed to a handful of pixels, colour-matched and pasted on the target
//!    face. Needs only detection, so it can appear while the swapper model is still loading.
//! 2. **fast**  – the real swapper with the cheap box mask only.
//! 3. **full**  – the real pipeline with every selected processor and mask.
//!
//! Detections and decoded images are cached, so tweaking a slider re-runs only the part that changed.
//! A request is cancelled by simply dropping the connection.

use crate::cache::Cache;
use crate::media::Media;
use crate::ranged::Scale;
use crate::{
    AppState,
    client_id::ClientId,
    control::Control,
    error::{CancellationToken, Cancelled, RunError},
    faces::{self, Face, matrix_by_landmark_5, warp_face_by_landmark_5},
    imgops::{Img, Mask},
    options::{FaceSelectorMode, MaskType, Processor, Size, Template},
    pipeline::{self, FrameJob, Source},
    processors::Frame,
    settings::{FaceKey, Settings},
    swapper,
    unit_id::UnitId,
};
use anyhow::Result;
use base64::Engine as _;
use serde::{Deserialize, Serialize};
use std::{
    collections::BTreeSet,
    path::{Path, PathBuf},
    sync::Arc,
    time::Instant,
};
use tokio::sync::mpsc;

/// Longest side of the frames previews work on.
const PREVIEW_DIM: usize = 1024;
/// Longest side for source images (identity only needs the face, not 12 megapixels).
pub const SOURCE_DIM: usize = 1536;
/// Side of the low-resolution face used by the fake tier.
const FAKE_PIXELS: usize = 32;

/// A picture previews work on: an upload, or one frame of a video upload.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct PictureKey {
    id: ClientId,
    frame: Option<u64>,
}

impl PictureKey {
    pub fn upload(id: &ClientId) -> Self {
        Self {
            id: id.clone(),
            frame: None,
        }
    }

    pub fn frame(id: &ClientId, frame: u64) -> Self {
        Self {
            id: id.clone(),
            frame: Some(frame),
        }
    }
}

/// A decoded picture and its alpha mask, shared by everything that looks at it.
#[derive(Clone)]
pub struct Decoded {
    pub img: Arc<Img>,
    pub mask: Arc<Mask>,
}

impl Decoded {
    fn new(img: Img, mask: Mask) -> Self {
        Self {
            img: Arc::new(img),
            mask: Arc::new(mask),
        }
    }
}

/// What previews keep between requests: decoded frames (with their alpha) and the faces found in them.
pub struct Caches {
    /// Per picture, the size it was decoded at.
    images: Cache<(PictureKey, usize), Decoded>,
    /// Per picture, the size it was decoded at and the detection settings.
    faces: Cache<(PictureKey, usize, FaceKey), Arc<[Face]>>,
}

impl Default for Caches {
    fn default() -> Self {
        Self {
            images: Cache::new(24),
            faces: Cache::new(64),
        }
    }
}

#[derive(Deserialize)]
pub struct Request {
    pub source_ids: Vec<ClientId>,
    pub target_id: ClientId,
    pub settings: Settings,
    /// Frame of a video target to preview (ignored for images).
    #[serde(default)]
    pub frame: u64,
}

/// What the UI is told while a preview works. The `tier` field is the UI's discriminator.
#[derive(Serialize)]
#[serde(tag = "tier", rename_all = "lowercase")]
enum Event {
    Status {
        message: Status,
    },
    Error {
        message: String,
    },
    /// Low-pixel swap: needs only the face models.
    Fake(FrameEvent),
    /// The real swap with only the box mask.
    Fast(FrameEvent),
    /// Everything the job would do.
    Full(FrameEvent),
    Done {
        ms: u64,
    },
}

#[derive(Serialize)]
struct FrameEvent {
    /// Since the request started.
    ms: u64,
    /// Spent computing this tier alone.
    compute_ms: u64,
    w: usize,
    h: usize,
    /// A JPEG data URL.
    image: String,
}

/// The progress messages the UI shows as a badge (it matches on these exact words).
#[derive(Clone, Copy, Serialize)]
enum Status {
    #[serde(rename = "waiting for uploads")]
    WaitingForUploads,
    #[serde(rename = "loading models")]
    LoadingModels,
    #[serde(rename = "loading face models")]
    LoadingFaceModels,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Tier {
    Fake,
    Fast,
    Full,
}

impl Tier {
    fn event(self, frame: FrameEvent) -> Event {
        match self {
            Self::Fake => Event::Fake(frame),
            Self::Fast => Event::Fast(frame),
            Self::Full => Event::Full(frame),
        }
    }

    /// The rough tiers are sent smaller: they only have to be there before the next one.
    fn jpeg_quality(self) -> u8 {
        if self == Self::Fake { 80 } else { 85 }
    }
}

type Tx = mpsc::Sender<String>;

/// One event as a line of newline-delimited JSON. `false`: the client went away.
async fn send(tx: &Tx, event: &Event) -> bool {
    match serde_json::to_string(event) {
        Ok(line) => tx.send(line + "\n").await.is_ok(),
        Err(_) => false,
    }
}

/// Source identity, target detections, and (for videos) the reference frame's detections.
#[derive(Clone)]
struct Prepared {
    source: Arc<Source>,
    detected: Arc<[Face]>,
    reference: Option<Arc<[Face]>>,
}

impl Prepared {
    fn job<'a>(
        &'a self,
        settings: &'a Settings,
        orig: &'a Img,
        voice: Option<&'a [f32]>,
    ) -> FrameJob<'a> {
        FrameJob {
            settings,
            source: &self.source,
            orig,
            detected: self.detected.to_vec(),
            reference: self.reference.as_deref(),
            voice,
        }
    }
}

fn to_data_url(frame: &Frame, quality: u8) -> Result<String> {
    // flatten transparency onto neutral grey so the preview shows what was removed
    let mut flat = frame.img.clone();
    for (i, px) in flat.data.as_chunks_mut::<3>().0.iter_mut().enumerate() {
        let a = frame.mask.data[i];
        if a < 0.999 {
            for v in px {
                *v = *v * a + 128.0 * (1.0 - a);
            }
        }
    }
    let mut bytes = Vec::new();
    let encoder = image::codecs::jpeg::JpegEncoder::new_with_quality(&mut bytes, quality);
    flat.to_rgb8().write_with_encoder(encoder)?;
    Ok(format!(
        "data:image/jpeg;base64,{}",
        base64::engine::general_purpose::STANDARD.encode(bytes)
    ))
}

/// A video frame as a preview-sized image (cached per upload + frame number).
fn load_video_frame(
    app: &AppState,
    id: &ClientId,
    path: &Path,
    frame: u64,
    dim: usize,
) -> Result<Decoded> {
    app.previews
        .images
        .get_or_try_insert_with((PictureKey::frame(id, frame), dim), || {
            decode_video_frame(app, id, path, frame, dim)
        })
}

fn decode_video_frame(
    app: &AppState,
    id: &ClientId,
    path: &Path,
    frame: u64,
    dim: usize,
) -> Result<Decoded> {
    let meta = match app.work.videos.get(id) {
        Some(m) => m,
        None => crate::video::probe(path)?,
    };
    let k = (dim as f64 / meta.width.max(meta.height) as f64).min(1.0);
    let size = crate::video::normalize_resolution(meta.width as f64 * k, meta.height as f64 * k);
    let img = crate::video::read_frame(
        path,
        &meta,
        frame.min(meta.frames.saturating_sub(1)),
        Size::new(size.w.max(2), size.h.max(2)),
    )?;
    let mut mask = Mask::new(img.w, img.h);
    mask.data.fill(1.0);
    Ok(Decoded::new(img, mask))
}

/// Decode (and downscale) an upload once; later requests reuse it.
pub fn load_image(app: &AppState, id: &ClientId, path: &Path, dim: usize) -> Result<Decoded> {
    app.previews
        .images
        .get_or_try_insert_with((PictureKey::upload(id), dim), || decode_image(path, dim))
}

fn decode_image(path: &Path, dim: usize) -> Result<Decoded> {
    let (mut img, mut mask) = pipeline::load_with_alpha(path)?;
    let (mut w, mut h) = (img.w, img.h);
    if w.max(h) > dim {
        let k = dim as f64 / w.max(h) as f64;
        (w, h) = (
            ((w as f64 * k) as usize).max(1),
            ((h as f64 * k) as usize).max(1),
        );
        img = img.resize(w, h);
        mask = mask.resize(w, h);
    }
    Ok(Decoded::new(img, mask))
}

/// The faces in `img` (a picture of size `dim` decoded from `picture`), detected once per detection settings.
pub fn cached_faces(
    app: &AppState,
    picture: &PictureKey,
    dim: usize,
    img: &Img,
    s: &Settings,
) -> Result<Arc<[Face]>> {
    let key = (picture.clone(), dim, s.face_key());
    app.previews.faces.get_or_try_insert_with(key, || {
        Ok::<_, anyhow::Error>(
            faces::detect_faces(&app.work.engine, img, &s.detector, s.needs_classifier())?.into(),
        )
    })
}

/// Face tracker for a video frame: the faces of the `target_frame_amount` frames on each side are detected (and cached
/// like any preview detection) and linked into tracks, so a face the detector missed on this frame can still appear.
fn tracked_faces(
    app: &AppState,
    id: &ClientId,
    path: &Path,
    frame: u64,
    s: &Settings,
    current: &Decoded,
) -> Result<Vec<Face>> {
    let total = match app.work.videos.get(id) {
        Some(meta) => meta.frames,
        None => crate::video::probe(path)?.frames,
    };
    let radius = i64::from(s.selector.target_frame_amount);
    let mut window: Vec<Arc<[Face]>> = Vec::new();
    for j in frame as i64 - radius..=frame as i64 + radius {
        if j < 0 || j as u64 >= total {
            window.push(Arc::from([])); // outside the video there is nothing to see
        } else if j as u64 == frame {
            window.push(cached_faces(
                app,
                &PictureKey::frame(id, frame),
                PREVIEW_DIM,
                &current.img,
                s,
            )?);
        } else {
            let img = load_video_frame(app, id, path, j as u64, PREVIEW_DIM)?;
            window.push(cached_faces(
                app,
                &PictureKey::frame(id, j as u64),
                PREVIEW_DIM,
                &img.img,
                s,
            )?);
        }
    }
    let slices: Vec<&[Face]> = window.iter().map(|faces| &**faces).collect();
    Ok(faces::track_faces(&slices, s.selector.tracker_score.get()))
}

/// The fake tier: low-resolution source face, colour matched to the target, soft-edged.
pub fn fake_swap(source_face: &Face, source_frame: &Img, target: &Face, frame: &mut Img) {
    const CROP: usize = 256;
    let template = Template::Arcface128;
    let (small, _) = warp_face_by_landmark_5(
        source_frame,
        &source_face.lm5_68,
        template,
        Size::square(FAKE_PIXELS),
    );
    let (target_small, _) =
        warp_face_by_landmark_5(frame, &target.lm5_68, template, Size::square(FAKE_PIXELS));

    // Reinhard-style transfer: give the squashed source face the target's lighting and skin tone.
    // Statistics are taken inside the face ellipse only; the target crop is mostly background otherwise.
    let weights = face_ellipse_mask(FAKE_PIXELS);
    let stats = |img: &Img| {
        let total: f32 = weights.data.iter().sum::<f32>().max(1e-3);
        let mut mean = [0f32; 3];
        img.data
            .as_chunks::<3>()
            .0
            .iter()
            .zip(&weights.data)
            .for_each(|(p, w)| (0..3).for_each(|c| mean[c] += p[c] * w / total));
        let mut var = [0f32; 3];
        img.data
            .as_chunks::<3>()
            .0
            .iter()
            .zip(&weights.data)
            .for_each(|(p, w)| (0..3).for_each(|c| var[c] += (p[c] - mean[c]).powi(2) * w / total));
        (mean, var.map(|v| v.sqrt().max(1.0)))
    };
    let ((sm, ss), (tm, ts)) = (stats(&small), stats(&target_small));
    let mut matched = small;
    matched
        .data
        .as_chunks_mut::<3>()
        .0
        .iter_mut()
        .for_each(|p| {
            for c in 0..3 {
                // blend the std ratio toward 1 so a flat target patch cannot blow contrast up
                let gain = (ts[c] / ss[c]).clamp(0.75, 1.35);
                p[c] = ((p[c] - sm[c]) * gain + tm[c]).clamp(0.0, 255.0);
            }
        });

    let crop = matched.resize(CROP, CROP);
    let mask = face_ellipse_mask(CROP);
    let affine = matrix_by_landmark_5(&target.lm5_68, template, Size::square(CROP));
    swapper::paste_back(frame, &crop, &mask, &affine);
}

/// Soft ellipse over the inner face of an `arcface_128` crop, so hair and background from the source stay out.
fn face_ellipse_mask(size: usize) -> Mask {
    let mut m = Mask::new(size, size);
    for (y, row) in m.rows_mut().enumerate() {
        for (x, [value]) in row.iter_mut().enumerate() {
            let (dx, dy) = (
                (x as f32 / size as f32 - 0.5) / 0.27,
                (y as f32 / size as f32 - 0.56) / 0.36,
            );
            let r = (dx * dx + dy * dy).sqrt();
            // 1 inside r<0.7, fading to 0 at r=1
            let t = ((1.0 - r) / 0.3).clamp(0.0, 1.0);
            *value = t * t * (3.0 - 2.0 * t);
        }
    }
    m
}

/// A preview run for one request. Everything blocking is pushed to `spawn_blocking`.
pub async fn run(app: Arc<AppState>, req: Request, tx: Tx) {
    // The blocking work stops when this function ends, whether it finished or the client went away.
    let cancel = CancellationToken::new();
    let _stop_work = cancel.clone().drop_guard();
    let outcome = tokio::select! {
        outcome = run_inner(&app, req, &tx, &cancel) => outcome,
        () = tx.closed() => return,
        () = app.shutting_down() => return,
    };
    if let Err(e) = outcome.map_err(RunError::from)
        && !matches!(e, RunError::Cancelled(_))
    {
        let _ = send(
            &tx,
            &Event::Error {
                message: e.to_string(),
            },
        )
        .await;
    }
}

/// Everything the blocking work of one request reads. Shared by the tiers, which each run on their own thread.
struct Inputs {
    app: Arc<AppState>,
    settings: Settings,
    target_id: ClientId,
    target_path: PathBuf,
    /// The previewed frame and its alpha mask.
    target: Decoded,
    frame: u64,
    sources: Vec<(ClientId, Decoded)>,
    audio: Option<PathBuf>,
    cancel: CancellationToken,
}

impl Inputs {
    fn is_video(&self) -> bool {
        Media::of(&self.target_path).is_video()
    }

    /// Source identity and target detections, cached across requests.
    fn prepare(&self) -> Result<Prepared> {
        let s = &self.settings;
        let sources: Vec<(ClientId, Arc<Img>)> = self
            .sources
            .iter()
            .map(|(id, decoded)| (id.clone(), decoded.img.clone()))
            .collect();
        let detect = |id: &ClientId, img: &Img| {
            Ok(cached_faces(&self.app, &PictureKey::upload(id), SOURCE_DIM, img, s)?.to_vec())
        };
        let source = pipeline::detect_source(detect, s, &sources, &self.cancel)?;
        let (id, frame, is_video) = (&self.target_id, self.frame, self.is_video());
        let tracked =
            is_video && s.selector.tracker_score.get() > 0.0 && s.selector.target_frame_amount > 0;
        let detected: Arc<[Face]> = if !s.needs_faces() {
            Arc::from([])
        } else if tracked {
            tracked_faces(&self.app, id, &self.target_path, frame, s, &self.target)?.into()
        } else {
            let picture = if is_video {
                PictureKey::frame(id, frame)
            } else {
                PictureKey::upload(id)
            };
            cached_faces(&self.app, &picture, PREVIEW_DIM, &self.target.img, s)?
        };
        // Reference selection on a video compares against faces from the chosen reference frame.
        let reference = if is_video
            && s.needs_faces()
            && s.selector.mode == FaceSelectorMode::Reference
            && u64::from(s.selector.reference_frame_number) != frame
        {
            let n = u64::from(s.selector.reference_frame_number);
            let img = load_video_frame(&self.app, id, &self.target_path, n, PREVIEW_DIM)?;
            Some(cached_faces(
                &self.app,
                &PictureKey::frame(id, n),
                PREVIEW_DIM,
                &img.img,
                s,
            )?)
        } else {
            None
        };
        Ok(Prepared {
            source: Arc::new(source),
            detected,
            reference,
        })
    }

    /// The fake tier: every selected face replaced by a low-resolution copy of the source face.
    fn fake(&self, prepared: &Prepared) -> Frame {
        let mut img = (*self.target.img).clone();
        let selected = faces::select_faces(
            prepared.detected.to_vec(),
            prepared.reference.as_deref(),
            prepared.source.face.as_ref(),
            &self.settings.selector,
        );
        if let (Some(face), Some(source_frame)) = (
            prepared.source.face.as_ref(),
            prepared.source.frame.as_deref(),
        ) {
            for target in &selected {
                fake_swap(face, source_frame, target, &mut img);
            }
        }
        Frame {
            img,
            mask: (*self.target.mask).clone(),
        }
    }

    /// Run `settings`' processors over the previewed frame.
    fn render(
        &self,
        settings: &Settings,
        prepared: Option<Prepared>,
        voice: Option<&[f32]>,
    ) -> Result<Frame> {
        let prepared = match prepared {
            Some(p) => p,
            None => self.prepare()?,
        };
        let work = Frame {
            img: (*self.target.img).clone(),
            mask: (*self.target.mask).clone(),
        };
        let job = prepared.job(settings, &self.target.img, voice);
        pipeline::process_frame(
            &self.app.work.engine,
            &self.app.work.registry,
            job,
            work,
            Control::quiet(&self.cancel),
        )
    }

    /// The lip syncer's mel frame for the previewed frame (relative to the trim start), computed once per audio file.
    fn voice(&self) -> Result<Option<Vec<f32>>> {
        let s = &self.settings;
        let (Some(path), true, Some(meta)) = (
            &self.audio,
            s.has(Processor::LipSyncer),
            self.app.work.videos.get(&self.target_id),
        ) else {
            return Ok(None);
        };
        let fps = s
            .output
            .video_fps
            .map(f64::from)
            .filter(|f| *f > 0.0)
            .unwrap_or(meta.fps)
            .min(meta.fps);
        let trim =
            crate::video::restrict_trim(meta.frames, s.output.trim_start, s.output.trim_end).0;
        let frames = crate::audio::cached_voice_frames(
            &self.app.work,
            path,
            fps,
            &s.voice_extractor_model,
            &self.cancel,
        )?;
        Ok(self
            .frame
            .checked_sub(trim)
            .and_then(|i| frames.get(i as usize).map(<[f32]>::to_vec)))
    }
}

/// The side of a run that talks to the client: progress messages, waiting for models, sending frames.
struct Stage<'a> {
    app: &'a Arc<AppState>,
    tx: &'a Tx,
    started: Instant,
}

impl Stage<'_> {
    async fn status(&self, status: Status) {
        send(self.tx, &Event::Status { message: status }).await;
    }

    /// Start preparing `units` and wait until they are ready.
    async fn models(&self, units: Vec<UnitId>, status: Status) -> Result<()> {
        self.app.readiness.ensure(units.clone());
        self.status(status).await;
        self.app.readiness.wait_ready(&units).await
    }

    /// Send a finished tier. The client having gone away ends the run.
    async fn show(&self, tier: Tier, computing_since: Instant, frame: &Frame) -> Result<()> {
        let image = to_data_url(frame, tier.jpeg_quality())?;
        let event = tier.event(FrameEvent {
            ms: self.started.elapsed().as_millis() as u64,
            compute_ms: computing_since.elapsed().as_millis() as u64,
            w: frame.img.w,
            h: frame.img.h,
            image,
        });
        if send(self.tx, &event).await {
            Ok(())
        } else {
            Err(Cancelled.into())
        }
    }

    /// Wait for `units`, run `work` on a blocking thread and send its frame.
    async fn tier(
        &self,
        tier: Tier,
        units: Vec<UnitId>,
        work: impl FnOnce() -> Result<Frame> + Send + 'static,
    ) -> Result<()> {
        self.models(units, Status::LoadingModels).await?;
        let since = Instant::now();
        let frame = tokio::task::spawn_blocking(work).await??;
        self.show(tier, since, &frame).await
    }
}

async fn run_inner(
    app: &Arc<AppState>,
    req: Request,
    tx: &Tx,
    cancel: &CancellationToken,
) -> Result<()> {
    let stage = Stage {
        app,
        tx,
        started: Instant::now(),
    };
    let mut s = req.settings;
    s.output.image_scale = Scale::of(1.0);
    let swaps = s.has(Processor::FaceSwapper);

    stage.status(Status::WaitingForUploads).await;
    let mut uploaded = Vec::new();
    for id in &req.source_ids {
        uploaded.push((id.clone(), app.uploads.wait(id).await?.path));
    }
    let target_path = app.uploads.wait(&req.target_id).await?.path;
    // An audio file among the sources drives the lip syncer; everything else is a face image.
    let is_audio = |path: &Path| crate::audio::is_audio_name(path);
    let audio = uploaded
        .iter()
        .find(|(_, p)| is_audio(p))
        .map(|(_, p)| p.clone());
    uploaded.retain(|(_, p)| !is_audio(p));

    // Which tiers apply to these settings?
    let mut fast = s.clone();
    fast.processors = vec![Processor::FaceSwapper];
    fast.mask.types = BTreeSet::from([MaskType::Box]);
    fast.face_swapper.pixel_boost =
        swapper::ModelOptions::load(&app.work.registry, &s.face_swapper.model)
            .map_or(Size::square(256), |o| Size::square(o.size.w));
    let fast_differs = swaps
        && (s.processors.len() > 1
            || s.mask.types.iter().any(|t| *t != MaskType::Box)
            || s.face_swapper.pixel_boost != fast.face_swapper.pixel_boost);

    // Decode once, off the async threads.
    let decode = {
        let (app, id, path, frame, uploaded) = (
            app.clone(),
            req.target_id.clone(),
            target_path.clone(),
            req.frame,
            uploaded.clone(),
        );
        move || -> Result<_> {
            let target = if Media::of(&path).is_video() {
                load_video_frame(&app, &id, &path, frame, PREVIEW_DIM)?
            } else {
                load_image(&app, &id, &path, PREVIEW_DIM)?
            };
            let sources = uploaded
                .iter()
                .map(|(id, p)| Ok((id.clone(), load_image(&app, id, p, SOURCE_DIM)?)))
                .collect::<Result<Vec<_>>>()?;
            Ok((target, sources))
        }
    };
    let (target, sources) = tokio::task::spawn_blocking(decode).await??;

    let has_faces = s.needs_faces();
    let inputs = Arc::new(Inputs {
        app: app.clone(),
        settings: s.clone(),
        target_id: req.target_id,
        target_path,
        target,
        frame: req.frame,
        sources,
        audio,
        cancel: cancel.clone(),
    });

    // Tier 1: fake swap, which needs only the detection models.
    let mut prepared: Option<Prepared> = None;
    if has_faces && swaps {
        stage
            .models(s.face_core_units(), Status::LoadingFaceModels)
            .await?;
        let work = inputs.clone();
        let (found, frame, since) = tokio::task::spawn_blocking(move || -> Result<_> {
            let prepared = work.prepare()?;
            let since = Instant::now(); // detection is not part of what the fake tier costs
            let frame = work.fake(&prepared);
            Ok((prepared, frame, since))
        })
        .await??;
        prepared = Some(found);
        stage.show(Tier::Fake, since, &frame).await?;
    }

    // Tier 2: real swap, box mask only.
    if has_faces && fast_differs {
        let (work, prepared) = (inputs.clone(), prepared.clone());
        stage
            .tier(Tier::Fast, fast.required_units(), move || {
                work.render(&fast, prepared, None)
            })
            .await?;
    }

    // Tier 3: everything the job would do.
    let work = inputs.clone();
    stage
        .tier(Tier::Full, s.required_units(), move || {
            let voice = work.voice()?;
            work.render(&work.settings, prepared, voice.as_deref())
        })
        .await?;

    send(
        tx,
        &Event::Done {
            ms: stage.started.elapsed().as_millis() as u64,
        },
    )
    .await;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn wire(event: &Event) -> serde_json::Value {
        serde_json::to_value(event).unwrap()
    }

    /// `web/app.js` reads these exact field and message names.
    #[test]
    fn events_keep_the_wire_format_the_ui_reads() {
        assert_eq!(
            wire(&Event::Status {
                message: Status::WaitingForUploads
            }),
            serde_json::json!({ "tier": "status", "message": "waiting for uploads" })
        );
        assert_eq!(
            wire(&Event::Status {
                message: Status::LoadingModels
            })["message"],
            "loading models"
        );
        assert_eq!(
            wire(&Event::Status {
                message: Status::LoadingFaceModels
            })["message"],
            "loading face models"
        );
        assert_eq!(
            wire(&Event::Error {
                message: "no face".into()
            }),
            serde_json::json!({ "tier": "error", "message": "no face" })
        );
        assert_eq!(
            wire(&Event::Done { ms: 12 }),
            serde_json::json!({ "tier": "done", "ms": 12 })
        );
        let frame = || FrameEvent {
            ms: 5,
            compute_ms: 3,
            w: 4,
            h: 2,
            image: "data:x".into(),
        };
        for (tier, name) in [
            (Tier::Fake, "fake"),
            (Tier::Fast, "fast"),
            (Tier::Full, "full"),
        ] {
            assert_eq!(
                wire(&tier.event(frame())),
                serde_json::json!({ "tier": name, "ms": 5, "compute_ms": 3, "w": 4, "h": 2, "image": "data:x" })
            );
        }
    }
}
