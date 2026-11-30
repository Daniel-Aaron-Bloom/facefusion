//! Image-to-image workflow: run the selected processors, in order,
//! over the target image.

use crate::{
    control::Control,
    engine::Engine,
    error::{Blocked, CancelExt, CancellationToken, RunError},
    faces::{self, Face},
    file_name::FileName,
    imgops::{Img, Mask},
    media::{ImageFormat, Media},
    options::{FaceSelectorOrder, Processor},
    processors::{self, Ctx, Frame},
    registry::Registry,
    settings::Settings,
    workspace::Workspace,
};
use anyhow::{Context, Result, bail};
use std::{
    path::{Path, PathBuf},
    sync::Arc,
};

/// Load an image, keeping its alpha channel as a separate 0..1 mask.
pub(crate) fn load_with_alpha(path: &Path) -> Result<(Img, Mask)> {
    let rgba = image::open(path)
        .with_context(|| format!("cannot read {}", path.display()))?
        .to_rgba8();
    let (w, h) = (rgba.width() as usize, rgba.height() as usize);
    let mut img = Img::new(w, h);
    let mut mask = Mask::new(w, h);
    for ((px, color), alpha) in rgba.pixels().zip(img.pixels_mut()).zip(&mut mask.data) {
        *color = [f32::from(px[0]), f32::from(px[1]), f32::from(px[2])];
        *alpha = f32::from(px[3]) / 255.0;
    }
    Ok((img, mask))
}

/// Source identity plus the image it came from (the swapper needs both).
pub struct Source {
    /// The first source image.
    pub frame: Option<Arc<Img>>,
    pub face: Option<Face>,
}

/// The source images and the audio track (at most one) among the uploaded `paths`, provided the settings can run on them.
pub fn sources_for(s: &Settings, paths: &[PathBuf]) -> Result<(Vec<PathBuf>, Option<PathBuf>)> {
    if s.processors.is_empty() {
        bail!("choose at least one processor");
    }
    let is_audio = |p: &&PathBuf| crate::audio::is_audio_name(p);
    let images: Vec<PathBuf> = paths.iter().filter(|p| !is_audio(p)).cloned().collect();
    if s.has(Processor::FaceSwapper) && images.is_empty() {
        bail!("the face swapper needs a source image");
    }
    Ok((images, paths.iter().find(is_audio).cloned()))
}

/// Load the source images and find the identity in them.
pub fn find_source(
    engine: &Engine,
    s: &Settings,
    images: &[PathBuf],
    cancel: &CancellationToken,
) -> Result<Source> {
    let detect =
        |_: &&Path, img: &Img| faces::detect_faces(engine, img, &s.detector, s.needs_classifier());
    let frames: Vec<(&Path, Arc<Img>)> = images
        .iter()
        .map(|p| Ok((p.as_path(), Arc::new(Img::load(p)?))))
        .collect::<Result<_>>()?;
    detect_source(detect, s, &frames, cancel)
}

/// Find the identity in the source images. Each is given with a key of the caller's choosing (a path, an upload id),
/// which `detect` receives along with the picture, so that callers can decide how detections are cached.
pub fn detect_source<K>(
    detect: impl Fn(&K, &Img) -> Result<Vec<Face>>,
    s: &Settings,
    sources: &[(K, Arc<Img>)],
    cancel: &CancellationToken,
) -> Result<Source> {
    let wants = s.has(Processor::FaceSwapper)
        || s.selector.gender.is_some_and(|g| g.is_auto())
        || s.selector.race.is_some_and(|r| r.is_auto());
    let mut face = None;
    if wants && !sources.is_empty() {
        let mut found_faces: Vec<Face> = Vec::new();
        for (key, frame) in sources {
            let mut found = detect(key, frame)?;
            faces::sort_faces(&mut found, FaceSelectorOrder::LargeSmall);
            if let Some(f) = found.into_iter().next() {
                found_faces.push(f);
            }
            cancel.check()?;
        }
        face = faces::average_identity(&found_faces);
        if s.has(Processor::FaceSwapper) && face.is_none() {
            bail!("no face detected in the source image(s)");
        }
    }
    Ok(Source {
        frame: sources.first().map(|(_, frame)| frame.clone()),
        face,
    })
}

/// One frame and everything the processors need to know about it.
pub struct FrameJob<'a> {
    pub settings: &'a Settings,
    pub source: &'a Source,
    /// The frame `detected` was found on (the frame being modified may be a scaled copy of it).
    pub orig: &'a Img,
    pub detected: Vec<Face>,
    /// Faces of the reference frame, for the "reference" face selector (`None`: `orig` is its own reference).
    pub reference: Option<&'a [Face]>,
    /// Mel frame of the voice for this frame (lip syncer); `None` means silence.
    pub voice: Option<&'a [f32]>,
}

/// Run the selected processors, in order, over one frame.
pub fn process_frame(
    engine: &Engine,
    registry: &Registry,
    job: FrameJob,
    work: Frame,
    control: Control,
) -> Result<Frame> {
    let FrameJob {
        settings: s,
        source,
        orig,
        detected,
        reference,
        voice,
    } = job;
    let target_faces = if s.needs_faces() {
        faces::select_faces(detected, reference, source.face.as_ref(), &s.selector)
    } else {
        vec![]
    };
    let ctx = Ctx {
        engine,
        registry,
        s,
        source_face: source.face.as_ref(),
        source_frame: source.frame.as_deref(),
        orig,
        faces: &target_faces,
        voice,
        cancel: control.token(),
    };

    let mut frame = work;
    let total = s.processors.len();
    for (i, &processor) in s.processors.iter().enumerate() {
        control.progress(
            i as f32 / total as f32,
            &format!(
                "{} ({} of {})",
                processor.as_str().replace('_', " "),
                i + 1,
                total
            ),
        );
        processors::apply(&ctx, processor, &mut frame)?;
        control.check()?;
    }
    Ok(frame)
}

/// One run: process `target` with the faces/audio in `sources` as `settings` say, and name the output after `run_id`.
#[derive(Clone, Copy)]
pub struct RunRequest<'a> {
    pub settings: &'a Settings,
    pub sources: &'a [PathBuf],
    pub target: &'a Path,
    /// What the target is, from the name it was uploaded with: it decides image or video and the output format.
    pub media: Media,
    pub run_id: &'a FileName,
}

/// Runs a request and returns the id of the file it wrote into the outputs folder.
pub fn run(ws: &Workspace, request: &RunRequest, control: Control) -> Result<FileName, RunError> {
    let done = match request.media {
        Media::Video(container) => crate::video::run(ws, request, container, control),
        Media::Image(format) => run_image(ws, request, format, control),
    };
    Ok(done?)
}

fn run_image(
    ws: &Workspace,
    request: &RunRequest,
    format: ImageFormat,
    control: Control,
) -> Result<FileName> {
    let RunRequest {
        settings: s,
        sources,
        target,
        run_id,
        ..
    } = *request;
    let engine = &ws.engine;
    let (images, _audio) = sources_for(s, sources)?;

    control.progress(0.01, "analysing content");
    if crate::content_analyser::analyse_image(ws, target)? {
        return Err(Blocked.into());
    }
    control.check()?;

    control.progress(0.03, "reading image");
    let (target_frame, target_mask) = load_with_alpha(target)?;
    control.check()?;

    control.progress(0.08, "finding source face");
    let source = find_source(engine, s, &images, control.token())?;

    let detected = if s.needs_faces() {
        control.progress(0.30, "finding target faces");
        faces::detect_faces(engine, &target_frame, &s.detector, s.needs_classifier())?
    } else {
        vec![]
    };
    control.check()?;

    // output_image_scale resizes the working frame; faces were found on the original and get scaled.
    let work = if (s.output.image_scale.get() - 1.0).abs() > f32::EPSILON {
        let (w, h) = (
            ((target_frame.w as f32 * s.output.image_scale.get()) as usize).max(1),
            ((target_frame.h as f32 * s.output.image_scale.get()) as usize).max(1),
        );
        Frame {
            img: target_frame.resize(w, h),
            mask: target_mask.resize(w, h),
        }
    } else {
        Frame {
            img: target_frame.clone(),
            mask: target_mask,
        }
    };

    let job = FrameJob {
        settings: s,
        source: &source,
        orig: &target_frame,
        detected,
        reference: None,
        voice: None,
    };
    let frame = control.within(0.35, 0.6, |part| {
        process_frame(engine, &ws.registry, job, work, part)
    })?;
    control.progress(0.97, "saving");
    save(ws, &frame, format, run_id, s)
}

fn save(
    ws: &Workspace,
    frame: &Frame,
    requested: ImageFormat,
    run_id: &FileName,
    s: &Settings,
) -> Result<FileName> {
    let has_alpha = frame.mask.data.iter().any(|v| *v < 0.999);
    let format = if has_alpha && !requested.keeps_alpha() {
        ImageFormat::Png
    } else {
        requested
    };
    let out_id: FileName = format!("{run_id}.{}", format.extension())
        .parse()
        .context("the output name")?;
    std::fs::create_dir_all(ws.outputs_dir())?;
    let path = ws.outputs_dir().join(&out_id);

    if has_alpha {
        let mut rgba = image::RgbaImage::new(frame.img.w as u32, frame.img.h as u32);
        let byte = |v: f32| v.round().clamp(0.0, 255.0) as u8;
        for ((px, c), alpha) in rgba
            .pixels_mut()
            .zip(frame.img.pixels())
            .zip(&frame.mask.data)
        {
            *px = image::Rgba([byte(c[0]), byte(c[1]), byte(c[2]), byte(alpha * 255.0)]);
        }
        rgba.save(&path)?;
        return Ok(out_id);
    }
    let rgb = frame.img.to_rgb8();
    if format == ImageFormat::Jpeg {
        let file = std::fs::File::create(&path)?;
        let encoder = image::codecs::jpeg::JpegEncoder::new_with_quality(
            std::io::BufWriter::new(file),
            s.output.image_quality.get().max(1),
        );
        rgb.write_with_encoder(encoder)?;
    } else {
        rgb.save(&path)?;
    }
    Ok(out_id)
}
