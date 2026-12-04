//! Image-to-image workflow: run the selected processors, in order,
//! over the target image.

use crate::{
    casting,
    control::Control,
    engine::Engine,
    error::{Blocked, CancelExt, CancellationToken, RunError},
    faces::{self, BBox, Face},
    file_name::FileName,
    imgops::{Img, Mask},
    media::{ImageFormat, Media},
    options::{FaceSelectorOrder, Processor, Size, SourceFaceMode},
    processors::{self, Ctx, Frame},
    registry::Registry,
    settings::{Settings, SourcePick, TargetPick},
    workspace::Workspace,
};
use anyhow::{Context, Result, bail};
use std::{
    collections::BTreeMap,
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

/// A face that can be swapped in, and the picture it was found in (the models that swap from a picture need both).
pub struct Identity {
    pub face: Face,
    pub frame: Arc<Img>,
    /// The faces of the source images it comes from: several when images are blended into one.
    pub origins: Vec<SourcePick>,
}

/// What the source images give: the faces that can be swapped in, in the order target faces are given them.
pub struct Source {
    pub identities: Vec<Identity>,
    /// Every face found in each face image, left to right (the order a pick counts in).
    pub seen: Vec<Vec<Face>>,
}

impl Source {
    /// The face the selector's `auto` gender and race follow.
    pub fn first_face(&self) -> Option<&Face> {
        self.identities.first().map(|identity| &identity.face)
    }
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

/// The index of the largest of `faces`.
fn largest(faces: &[Face]) -> Option<usize> {
    let mut best: Option<(usize, f64)> = None;
    for (i, face) in faces.iter().enumerate() {
        let area = face.bbox.area();
        if best.is_none_or(|(_, most)| area > most) {
            best = Some((i, area));
        }
    }
    best.map(|(i, _)| i)
}

/// Find the faces to swap in among the source images, which `s.source` says how to read. Each image is given with a key
/// of the caller's choosing (a path, an upload id), which `detect` receives along with the picture, so that callers
/// can decide how detections are cached. Having found no face to swap in is not an error here: see [`detect_source`].
pub fn detect_identities<K>(
    detect: impl Fn(&K, &Img) -> Result<Vec<Face>>,
    s: &Settings,
    sources: &[(K, Arc<Img>)],
    cancel: &CancellationToken,
) -> Result<Source> {
    let wants = s.has(Processor::FaceSwapper)
        || s.selector.gender.is_some_and(|g| g.is_auto())
        || s.selector.race.is_some_and(|r| r.is_auto());
    let mut seen: Vec<Vec<Face>> = Vec::new();
    if wants {
        for (key, frame) in sources {
            let mut found = detect(key, frame)?;
            faces::sort_faces(&mut found, FaceSelectorOrder::LeftRight);
            seen.push(found);
            cancel.check()?;
        }
    }
    let largest_of = |image: usize| largest(&seen[image]).map(|face| SourcePick { image, face });
    // one identity made of the faces at `origins` (the ones that are not there are skipped): their identities are
    // averaged; the models that swap from a picture use the first face's, which is where the landmarks are
    let identity_of = |origins: &[SourcePick]| {
        let origins: Vec<SourcePick> = origins
            .iter()
            .copied()
            .filter(|o| seen.get(o.image).is_some_and(|found| o.face < found.len()))
            .collect();
        let first = *origins.first()?;
        let found: Vec<Face> = origins
            .iter()
            .map(|o| seen[o.image][o.face].clone())
            .collect();
        let face = match origins.len() {
            1 => found.into_iter().next()?,
            _ => faces::average_identity(&found)?,
        };
        Some(Identity {
            face,
            frame: sources[first.image].1.clone(),
            origins,
        })
    };
    let each = |picks: Vec<SourcePick>| -> Vec<Identity> {
        picks
            .into_iter()
            .filter_map(|p| identity_of(&[p]))
            .collect()
    };
    let identities = match s.source.mode {
        SourceFaceMode::Blend => {
            let largest: Vec<SourcePick> = (0..seen.len()).filter_map(largest_of).collect();
            // several photos of one person are averaged, one photo is what it is (but as a copy, as upstream does)
            let averaged = faces::average_identity(
                &largest
                    .iter()
                    .map(|o| seen[o.image][o.face].clone())
                    .collect::<Vec<_>>(),
            );
            averaged
                .zip(largest.first().copied())
                .map(|(face, first)| Identity {
                    face,
                    frame: sources[first.image].1.clone(),
                    origins: largest,
                })
                .into_iter()
                .collect()
        }
        SourceFaceMode::PerImage => each((0..seen.len()).filter_map(largest_of).collect()),
        SourceFaceMode::All => each(
            seen.iter()
                .enumerate()
                .flat_map(|(image, found)| {
                    (0..found.len()).map(move |face| SourcePick { image, face })
                })
                .collect(),
        ),
        SourceFaceMode::Picked => s
            .source
            .picks
            .iter()
            .filter_map(|group| identity_of(group))
            .collect(),
    };
    Ok(Source { identities, seen })
}

/// [`detect_identities`], for a swap that cannot go on without a face to swap in.
pub fn detect_source<K>(
    detect: impl Fn(&K, &Img) -> Result<Vec<Face>>,
    s: &Settings,
    sources: &[(K, Arc<Img>)],
    cancel: &CancellationToken,
) -> Result<Source> {
    let source = detect_identities(detect, s, sources, cancel)?;
    if s.has(Processor::FaceSwapper) && source.identities.is_empty() {
        if s.source.mode == SourceFaceMode::Picked && s.source.picks.iter().all(Vec::is_empty) {
            bail!("pick the faces of the source image(s) to swap in");
        }
        bail!("no face detected in the source image(s)");
    }
    Ok(source)
}

/// The faces of one frame that are processed, and what is known about each.
pub struct Selection {
    /// The faces the face selector processes (and, once target faces were painted, those too): what every processor but
    /// the face swapper works on.
    pub faces: Vec<Face>,
    /// The faces the face swapper works on: the selected ones, or, once target faces were painted, those of the frame
    /// that are like them, and the selected ones nobody painted.
    pub swap_faces: Vec<Face>,
    /// The number of each of `swap_faces` (`None`: it has none).
    pub numbers: Vec<Option<usize>>,
    /// The source face (an index into [`Source::identities`]) each of `swap_faces` takes; `None`: it is left alone.
    pub cast: Vec<Option<usize>>,
    /// The painted face each of `faces` (and `swap_faces`, which are the same faces while anything is painted or
    /// swapped) is, whose settings it is processed with; `None`: it is processed with the defaults.
    pub groups: Vec<Option<usize>>,
}

impl Selection {
    /// Pick the faces `s` processes among the `detected` ones, and give each face to swap its source face. `reference`
    /// are the faces of the reference frame of a video (`None`: the frame is its own reference); `targets` are the faces
    /// the picked target faces stand for (see [`resolve_targets`]).
    pub fn of(
        s: &Settings,
        source: &Source,
        detected: Vec<Face>,
        reference: Option<&[Face]>,
        targets: &[Vec<Face>],
    ) -> Self {
        let first = source.first_face();
        let swaps = s.has(Processor::FaceSwapper);
        let painted = !s.source.targets.is_empty();
        // the filters on gender, race and age decide which faces there are at all
        let detected = faces::filter_faces(detected, first, &s.selector);
        // the frame's own faces are kept when they are what the others are numbered among, or what is swapped
        let own = ((swaps && reference.is_none()) || painted).then(|| detected.clone());
        let mut faces = faces::select_faces(detected, reference, first, &s.selector);
        if !swaps && !painted {
            return Self {
                groups: vec![None; faces.len()],
                faces,
                swap_faces: vec![],
                numbers: vec![],
                cast: vec![],
            };
        }
        let within = s.selector.reference_distance.get();
        let (swap_faces, numbers, groups) = if painted {
            // the painted faces of the frame, and the faces nobody painted that the selector processes
            let all = own.unwrap_or_default();
            let capacity: Vec<usize> = s.source.targets.iter().map(TargetPick::per_frame).collect();
            let numbers = casting::numbers_of(&all, targets, &capacity, within);
            let (swap_faces, numbers): (Vec<Face>, Vec<Option<usize>>) = all
                .into_iter()
                .zip(numbers)
                .filter(|(face, number)| {
                    number.is_some()
                        || faces
                            .iter()
                            .any(|f| Arc::ptr_eq(&f.embedding, &face.embedding))
                })
                .unzip();
            // the other processors work on the same faces: the painted ones are processed too
            faces.clone_from(&swap_faces);
            // a painted face is a group of its own, with the settings it chose
            let groups = numbers.clone();
            (swap_faces, numbers, groups)
        } else {
            let numbered: Vec<Vec<Face>> = faces::sort_and_filter(
                reference.map(<[Face]>::to_vec).or(own).unwrap_or_default(),
                first,
                &s.selector,
            )
            .into_iter()
            .map(|face| vec![face])
            .collect();
            let numbers = casting::numbers_of(&faces, &numbered, &[], within);
            let groups = vec![None; faces.len()];
            (faces.clone(), numbers, groups)
        };
        let mut cast = if swaps {
            casting::cast(&numbers, &s.source, source.identities.len())
        } else {
            vec![None; numbers.len()]
        };
        // a face whose group does not swap (it chose its own processors) is left alone
        for (taken, group) in cast.iter_mut().zip(&groups) {
            let swapped = match group.and_then(|g| s.source.targets.get(g)) {
                Some(pick) => pick.processors().map_or_else(
                    || s.processors.contains(&Processor::FaceSwapper),
                    |list| list.contains(&Processor::FaceSwapper),
                ),
                None => s.processors.contains(&Processor::FaceSwapper),
            };
            if !swapped {
                *taken = None;
            }
        }
        Self {
            faces,
            swap_faces,
            numbers,
            cast,
            groups,
        }
    }
}

/// How much of a face a picked place has to cover for the face to be the one picked (intersection over union): the
/// detector may not draw a face's box exactly as it did when the user clicked.
const PICK_OVERLAP: f64 = 0.3;

/// The faces the picked target faces stand for: for each of them, the face found where each of its places was clicked
/// (a place with no face in it any more gives nothing). `faces_at` tells the faces of a frame and the size of the
/// picture they were found in; it is asked once for each frame.
pub fn resolve_targets(
    picks: &[TargetPick],
    mut faces_at: impl FnMut(u64) -> Result<(Arc<[Face]>, Size)>,
) -> Result<Vec<Vec<Face>>> {
    let mut frames: BTreeMap<u64, (Arc<[Face]>, Size)> = BTreeMap::new();
    let mut resolved = Vec::new();
    for pick in picks {
        let mut group = Vec::new();
        for sample in &pick.samples {
            if let std::collections::btree_map::Entry::Vacant(entry) = frames.entry(sample.frame) {
                entry.insert(faces_at(sample.frame)?);
            }
            let (found, size) = &frames[&sample.frame];
            let [x1, y1, x2, y2] = sample.bbox.map(f64::from);
            let (w, h) = (size.w as f64, size.h as f64);
            let place = BBox::new(x1 * w, y1 * h, x2 * w, y2 * h);
            let best = found
                .iter()
                .map(|face| (face.bbox.overlap(&place), face))
                .filter(|(overlap, _)| *overlap >= PICK_OVERLAP)
                .max_by(|a, b| a.0.total_cmp(&b.0));
            group.extend(best.map(|(_, face)| face.clone()));
        }
        resolved.push(group);
    }
    Ok(resolved)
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
    /// The faces the picked target faces stand for, one list for each (see [`resolve_targets`]).
    pub targets: &'a [Vec<Face>],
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
    let mut staged = Staged::new(job, work);
    let total = staged.stages();
    for stage in 0..total {
        control.progress(
            stage as f32 / total as f32,
            &format!(
                "{} ({} of {})",
                staged.order[stage].as_str().replace('_', " "),
                stage + 1,
                total
            ),
        );
        staged.run_stage(engine, registry, stage, control.token())?;
    }
    Ok(staged.frame)
}

/// One frame on its way through the processors: what is decided once for the frame (the faces, the order, the settings
/// of the painted faces), and the picture so far. [`process_frame`] runs every stage of one frame; a video that has to
/// load its models in turn runs one stage for many frames, then the next, so that each model is loaded once for all of
/// them.
pub struct Staged<'a> {
    s: &'a Settings,
    source: &'a Source,
    orig: &'a Img,
    voice: Option<&'a [f32]>,
    selection: Selection,
    /// Every face found on the frame.
    everyone: Vec<Face>,
    /// What the faces that chose their own settings are processed with.
    groups: Vec<Settings>,
    parts: Vec<Part>,
    /// The default processors in their order, then the ones only some faces chose.
    order: Vec<Processor>,
    pub frame: Frame,
}

impl<'a> Staged<'a> {
    pub fn new(job: FrameJob<'a>, work: Frame) -> Self {
        let FrameJob {
            settings: s,
            source,
            orig,
            detected,
            reference,
            targets,
            voice,
        } = job;
        let everyone = detected.clone();
        let selection = if s.needs_faces() {
            Selection::of(s, source, detected, reference, targets)
        } else {
            Selection {
                faces: vec![],
                swap_faces: vec![],
                numbers: vec![],
                cast: vec![],
                groups: vec![],
            }
        };
        let groups = s.group_settings();
        let parts = split_into_parts(&selection, groups.len());
        let mut order = s.processors.clone();
        for group in &groups {
            for &processor in &group.processors {
                if !order.contains(&processor) {
                    order.push(processor);
                }
            }
        }
        Self {
            s,
            source,
            orig,
            voice,
            selection,
            everyone,
            groups,
            parts,
            order,
            frame: work,
        }
    }

    /// How many stages there are; the same for every frame of a run.
    pub fn stages(&self) -> usize {
        self.order.len()
    }

    /// Run stage number `stage` over the frame.
    pub fn run_stage(
        &mut self,
        engine: &Engine,
        registry: &Registry,
        stage: usize,
        cancel: &CancellationToken,
    ) -> Result<()> {
        let (s, processor) = (self.s, self.order[stage]);
        let ctx = Ctx {
            engine,
            registry,
            s,
            source: self.source,
            orig: self.orig,
            faces: &self.selection.faces,
            everyone: &self.everyone,
            swap_faces: &self.selection.swap_faces,
            cast: &self.selection.cast,
            voice: self.voice,
            cancel,
        };
        let frame = &mut self.frame;
        if processor.needs_faces() {
            // the faces with the defaults, then each painted face with what it chose
            if s.processors.contains(&processor) {
                let part = &self.parts[0];
                let own = Ctx {
                    faces: &part.faces,
                    swap_faces: &part.swap_faces,
                    cast: &part.cast,
                    ..ctx
                };
                processors::apply(&own, processor, frame)?;
            }
            for (g, settings) in self.groups.iter().enumerate() {
                let part = &self.parts[g + 1];
                if !settings.processors.contains(&processor) || part.faces.is_empty() {
                    continue;
                }
                let own = Ctx {
                    s: settings,
                    faces: &part.faces,
                    swap_faces: &part.swap_faces,
                    cast: &part.cast,
                    ..ctx
                };
                processors::apply(&own, processor, frame)?;
            }
        } else if s.processors.contains(&processor) {
            // the whole frame, once
            processors::apply(&ctx, processor, frame)?;
        }
        cancel.check()?;
        Ok(())
    }
}

/// The faces of one group (the faces nobody painted, then each painted face) and what the face swapper does to them.
#[derive(Default)]
struct Part {
    faces: Vec<Face>,
    swap_faces: Vec<Face>,
    cast: Vec<Option<usize>>,
}

/// Split a selection by the painted face each of its faces is: `[the defaults' part, the first painted face's, ...]`.
fn split_into_parts(selection: &Selection, painted: usize) -> Vec<Part> {
    let mut parts: Vec<Part> = (0..=painted).map(|_| Part::default()).collect();
    let part = |group: Option<usize>| group.map_or(0, |g| (g + 1).min(painted));
    for (face, group) in selection.faces.iter().zip(&selection.groups) {
        parts[part(*group)].faces.push(face.clone());
    }
    // the swapper's faces are the same ones, in the same order, while anything is painted or swapped
    if selection.swap_faces.len() == selection.groups.len() {
        for ((face, taken), group) in selection
            .swap_faces
            .iter()
            .zip(&selection.cast)
            .zip(&selection.groups)
        {
            let swap = &mut parts[part(*group)];
            swap.swap_faces.push(face.clone());
            swap.cast.push(*taken);
        }
    }
    parts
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

    // an image has one picture, whichever frame a picked face names
    let targets = resolve_targets(&s.source.targets, |_| {
        Ok((
            Arc::from(detected.as_slice()),
            Size::new(target_frame.w, target_frame.h),
        ))
    })?;
    let job = FrameJob {
        settings: s,
        source: &source,
        orig: &target_frame,
        detected,
        reference: None,
        targets: &targets,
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        faces::BBox,
        options::FaceSelectorMode,
        settings::{FaceAssignment, TargetSample},
    };

    /// A face at `x` of the given `size`, whose identity says it is number `id`.
    fn face(id: f32, x: f64, size: f64) -> Face {
        let at = [[x, 0.0]; 5];
        Face {
            bbox: BBox::new(x, 0.0, x + size, size),
            detector_score: 0.9,
            lm5: at,
            lm5_68: at,
            lm68: [[x, 0.0]; 68],
            embedding: Arc::from([id, 0.0]),
            embedding_norm: Arc::from(unit_direction(id)),
            gender: None,
            age: None,
            race: None,
        }
    }

    /// Person `id` as a point of the unit circle, a quarter turn from the person before (so that nobody is alike).
    fn unit_direction(id: f32) -> [f32; 2] {
        let angle = (id * 90.0).to_radians();
        [angle.cos(), angle.sin()]
    }

    fn ids(source: &Source) -> Vec<f32> {
        source
            .identities
            .iter()
            .map(|i| i.face.embedding[0])
            .collect()
    }

    /// Two images: the first has faces 1 (right, small) and 2 (left, large); the second has 3 (left) and 4 (right, large).
    fn sources() -> Vec<(usize, Arc<Img>)> {
        (0..2).map(|i| (i, Arc::new(Img::new(4, 4)))).collect()
    }

    /// Has the signature the detection callback has.
    #[allow(clippy::trivially_copy_pass_by_ref, clippy::unnecessary_wraps)]
    fn detect(key: &usize, _: &Img) -> Result<Vec<Face>> {
        Ok(match key {
            0 => vec![face(1.0, 50.0, 10.0), face(2.0, 0.0, 30.0)],
            _ => vec![face(3.0, 0.0, 20.0), face(4.0, 60.0, 40.0)],
        })
    }

    fn identities(settings: &Settings) -> Result<Source> {
        detect_source(detect, settings, &sources(), &CancellationToken::new())
    }

    #[test]
    fn images_are_blended_into_one_face_unless_told_otherwise() {
        let source = identities(&Settings::default()).unwrap();
        // the largest face of each image (2 and 4), averaged
        assert_eq!(ids(&source), [3.0]);
        assert_eq!(
            source.identities[0].origins,
            [
                SourcePick { image: 0, face: 0 },
                SourcePick { image: 1, face: 1 }
            ]
        );
        // every face was seen, left to right
        assert_eq!(source.seen[0][0].embedding[0], 2.0);
        assert_eq!(source.seen[0][1].embedding[0], 1.0);
    }

    #[test]
    fn each_image_or_each_face_can_be_a_source_face_of_its_own() {
        let mut s = Settings::default();
        s.source.mode = SourceFaceMode::PerImage;
        assert_eq!(ids(&identities(&s).unwrap()), [2.0, 4.0]);
        s.source.mode = SourceFaceMode::All;
        assert_eq!(
            ids(&identities(&s).unwrap()),
            [2.0, 1.0, 3.0, 4.0],
            "image by image, left to right"
        );
    }

    #[test]
    fn picked_faces_are_used_in_the_order_they_were_picked() {
        let mut s = Settings::default();
        s.source.mode = SourceFaceMode::Picked;
        s.source.picks = vec![
            vec![SourcePick { image: 1, face: 1 }],
            vec![SourcePick { image: 0, face: 0 }],
            vec![SourcePick { image: 5, face: 0 }], // no such image
            vec![SourcePick { image: 0, face: 9 }], // no such face
            vec![],
        ];
        let source = identities(&s).unwrap();
        assert_eq!(
            ids(&source),
            [4.0, 2.0],
            "a face that is not there gives no source face"
        );
        assert_eq!(
            source.identities[1].origins,
            [SourcePick { image: 0, face: 0 }]
        );

        s.source.picks.clear();
        let error = identities(&s).err().unwrap().to_string();
        assert!(error.contains("pick the faces"), "{error}");
    }

    #[test]
    fn faces_picked_together_are_one_source_face_made_of_all_of_them() {
        let mut s = Settings::default();
        s.source.mode = SourceFaceMode::Picked;
        s.source.picks = vec![
            // two pictures of one person (the faces 2 and 4) and a face that is not there
            vec![
                SourcePick { image: 0, face: 0 },
                SourcePick { image: 1, face: 1 },
                SourcePick { image: 0, face: 9 },
            ],
            vec![SourcePick { image: 0, face: 1 }],
        ];
        let source = identities(&s).unwrap();
        assert_eq!(
            ids(&source),
            [3.0, 1.0],
            "the first is the average of the two"
        );
        assert_eq!(
            source.identities[0].origins,
            [
                SourcePick { image: 0, face: 0 },
                SourcePick { image: 1, face: 1 }
            ]
        );
    }

    #[test]
    fn a_source_without_faces_is_an_error_only_for_a_swap() {
        let none = |_: &usize, _: &Img| Ok(vec![]);
        let run = |s: &Settings| detect_source(none, s, &sources(), &CancellationToken::new());
        assert!(run(&Settings::default()).is_err());
        let s = Settings {
            processors: vec![Processor::FaceEnhancer],
            ..Settings::default()
        };
        assert!(run(&s).unwrap().identities.is_empty());
    }

    #[test]
    fn faces_are_numbered_and_cast_as_the_selector_orders_them() {
        let mut s = Settings::default();
        s.source.mode = SourceFaceMode::PerImage;
        s.selector.mode = FaceSelectorMode::Many;
        s.selector.order = FaceSelectorOrder::LeftRight;
        let source = identities(&s).unwrap();
        // a group picture: three people, left to right 10, 11, 12
        let group = vec![
            face(12.0, 80.0, 10.0),
            face(10.0, 0.0, 10.0),
            face(11.0, 40.0, 10.0),
        ];
        let selection = Selection::of(&s, &source, group, None, &[]);
        let order: Vec<f32> = selection.faces.iter().map(|f| f.embedding[0]).collect();
        assert_eq!(order, [10.0, 11.0, 12.0]);
        assert_eq!(selection.numbers, [Some(0), Some(1), Some(2)]);
        assert_eq!(
            selection.swap_faces.len(),
            3,
            "the selected faces are swapped"
        );
        assert_eq!(
            selection.cast,
            [Some(0), Some(1), Some(0)],
            "two source faces for three people: the third starts over"
        );

        // the same people in a video frame where they have changed places: they keep their source faces
        let reference = vec![
            face(10.0, 0.0, 10.0),
            face(11.0, 40.0, 10.0),
            face(12.0, 80.0, 10.0),
        ];
        let frame = vec![face(11.0, 0.0, 10.0), face(10.0, 40.0, 10.0)];
        let moved = Selection::of(&s, &source, frame, Some(&reference), &[]);
        assert_eq!(moved.numbers, [Some(1), Some(0)]);
        assert_eq!(moved.cast, [Some(1), Some(0)]);
    }

    /// The place of `face(_, x, size)` in a picture 100 wide and 100 high, as a pick records it.
    fn place(frame: u64, x: f64, size: f64) -> TargetSample {
        TargetSample {
            frame,
            bbox: [
                (x / 100.0) as f32,
                0.0,
                ((x + size) / 100.0) as f32,
                (size / 100.0) as f32,
            ],
        }
    }

    #[test]
    fn picked_target_faces_are_found_again_where_they_were_clicked() {
        let picks = vec![
            TargetPick::new(vec![place(0, 0.0, 20.0), place(7, 60.0, 20.0)]),
            // the second place has no face in it
            TargetPick::new(vec![place(7, 0.0, 20.0), place(0, 90.0, 5.0)]),
        ];
        let mut asked = Vec::new();
        let found = resolve_targets(&picks, |frame| {
            asked.push(frame);
            let faces = match frame {
                0 => vec![face(1.0, 1.0, 20.0), face(2.0, 50.0, 20.0)],
                _ => vec![face(2.0, 61.0, 19.0), face(3.0, 0.0, 20.0)],
            };
            Ok((faces.into(), Size::new(100, 100)))
        })
        .unwrap();
        let ids: Vec<Vec<f32>> = found
            .iter()
            .map(|group| group.iter().map(|f| f.embedding[0]).collect())
            .collect();
        // a box a little off is still the face; a place with no face gives nothing
        assert_eq!(ids, [vec![1.0, 2.0], vec![3.0]]);
        assert_eq!(asked, [0, 7], "each frame is looked at once");
    }

    #[test]
    fn painted_faces_are_swapped_whatever_the_selector_says_and_the_others_follow_it() {
        let mut s = Settings::default();
        s.source.mode = SourceFaceMode::PerImage;
        s.selector.mode = FaceSelectorMode::One; // the selector would take only the first face (the largest)
        s.source.targets = vec![TargetPick::new(vec![]), TargetPick::new(vec![])];
        s.source.assignments = vec![
            FaceAssignment {
                face: 1,
                source: Some(0),
            },
            FaceAssignment {
                face: 0,
                source: Some(1),
            },
        ];
        let source = identities(&s).unwrap();
        let (alice, bob, stranger) = (
            face(10.0, 0.0, 30.0),
            face(11.0, 40.0, 10.0),
            face(12.0, 80.0, 10.0),
        );
        let painted = vec![vec![bob.clone()], vec![stranger.clone()]];
        let frame = vec![alice.clone(), bob.clone(), stranger.clone()];
        let selection = Selection::of(&s, &source, frame.clone(), None, &painted);
        let swapped: Vec<f32> = selection
            .swap_faces
            .iter()
            .map(|f| f.embedding[0])
            .collect();
        assert_eq!(
            swapped,
            [10.0, 11.0, 12.0],
            "the painted ones and the one the selector takes"
        );
        assert_eq!(selection.numbers, [None, Some(0), Some(1)]);
        assert_eq!(
            selection.cast,
            [None, Some(1), Some(0)],
            "the painted faces take what they were given, and the selector's face nothing, as nothing was said of it"
        );
        assert_eq!(
            selection.faces.len(),
            3,
            "everything else follows too: the painted faces are processed"
        );

        // with a source face for the faces nobody painted, the selector's face takes it
        s.source.rest = Some(1);
        let rest = Selection::of(&s, &source, frame.clone(), None, &painted);
        assert_eq!(rest.cast, [Some(1), Some(1), Some(0)]);

        // and with the selector set to none, nobody else is swapped
        s.selector.mode = FaceSelectorMode::Picked;
        let only = Selection::of(&s, &source, frame, None, &painted);
        assert_eq!(only.numbers, [Some(0), Some(1)]);
        assert_eq!(only.cast, [Some(1), Some(0)]);
        assert_eq!(only.faces.len(), 2);
        let unfound = Selection::of(&s, &source, vec![alice], None, &painted);
        assert!(unfound.swap_faces.is_empty());
    }

    #[test]
    fn a_face_group_clicked_twice_in_a_picture_is_two_faces_of_it() {
        // a person and their reflection: both clicked, and made one face group
        let mut s = Settings::default();
        s.source.mode = SourceFaceMode::PerImage;
        s.source.targets = vec![TargetPick::new(vec![
            place(0, 0.0, 20.0),
            place(0, 60.0, 20.0),
        ])];
        s.source.assignments = vec![FaceAssignment {
            face: 0,
            source: Some(1),
        }];
        let source = identities(&s).unwrap();
        let (person, reflection, stranger) = (
            face(10.0, 0.0, 20.0),
            face(10.0, 60.0, 20.0),
            face(11.0, 30.0, 20.0),
        );
        let frame = vec![person.clone(), stranger.clone(), reflection.clone()];
        let found = resolve_targets(&s.source.targets, |_| {
            Ok((frame.clone().into(), Size::new(100, 100)))
        })
        .unwrap();
        assert_eq!(found[0].len(), 2);
        let selection = Selection::of(&s, &source, frame.clone(), None, &found);
        assert_eq!(
            selection.numbers,
            [Some(0), Some(0)],
            "both faces are the group's, the stranger is not"
        );
        assert_eq!(
            selection.cast,
            [Some(1), Some(1)],
            "and take what it was given"
        );
        assert_eq!(selection.groups, [Some(0), Some(0)]);

        // clicked once, the group is one face of the picture: the other is a lookalike, which has no number
        s.source.targets = vec![TargetPick::new(vec![place(0, 0.0, 20.0)])];
        let once = resolve_targets(&s.source.targets, |_| {
            Ok((frame.clone().into(), Size::new(100, 100)))
        })
        .unwrap();
        let selection = Selection::of(&s, &source, frame, None, &once);
        assert_eq!(selection.numbers, [Some(0), None]);
    }

    #[test]
    fn one_source_face_can_take_every_face_that_would_have_taken_turns() {
        let mut s = Settings::default();
        s.source.mode = SourceFaceMode::PerImage;
        s.selector.mode = FaceSelectorMode::Many;
        s.selector.order = FaceSelectorOrder::LeftRight;
        let source = identities(&s).unwrap();
        let group = vec![
            face(10.0, 0.0, 10.0),
            face(11.0, 40.0, 10.0),
            face(12.0, 80.0, 10.0),
        ];
        assert_eq!(
            Selection::of(&s, &source, group.clone(), None, &[]).cast,
            [Some(0), Some(1), Some(0)]
        );
        s.source.rest = Some(1);
        assert_eq!(
            Selection::of(&s, &source, group, None, &[]).cast,
            [Some(1), Some(1), Some(1)]
        );
    }

    #[test]
    fn a_painted_face_that_chose_no_swapper_is_left_alone_and_filters_come_first() {
        let mut s = Settings::default();
        s.source.mode = SourceFaceMode::PerImage;
        s.selector.mode = FaceSelectorMode::Picked;
        let mut no_swap = TargetPick::new(vec![]);
        no_swap
            .overrides
            .insert("processors".into(), serde_json::json!(["face_enhancer"]));
        s.source.targets = vec![TargetPick::new(vec![]), no_swap];
        let source = identities(&s).unwrap();
        let (alice, bob) = (face(10.0, 0.0, 30.0), face(11.0, 40.0, 10.0));
        let painted = vec![vec![alice.clone()], vec![bob.clone()]];
        let selection = Selection::of(
            &s,
            &source,
            vec![alice.clone(), bob.clone()],
            None,
            &painted,
        );
        assert_eq!(selection.groups, [Some(0), Some(1)]);
        assert_eq!(
            selection.cast,
            [Some(0), None],
            "the second face chose not to be swapped"
        );
        assert!(s.has(Processor::FaceEnhancer), "and chose the enhancer");

        // a face the filters leave out is not there to be painted
        let (mut old, mut young) = (alice.clone(), bob.clone());
        old.age = Some((60, 70));
        young.age = Some((20, 25));
        s.selector.age_end = Some(30);
        let only_bob = Selection::of(&s, &source, vec![old, young], None, &painted);
        assert_eq!(only_bob.groups, [Some(1)]);
    }

    #[test]
    fn faces_are_split_by_the_painted_face_they_are() {
        let faces = vec![
            face(1.0, 0.0, 10.0),
            face(2.0, 20.0, 10.0),
            face(3.0, 40.0, 10.0),
        ];
        let selection = Selection {
            faces: faces.clone(),
            swap_faces: faces,
            numbers: vec![Some(1), None, Some(0)],
            cast: vec![Some(0), Some(1), None],
            groups: vec![Some(1), None, Some(0)],
        };
        let parts = split_into_parts(&selection, 2);
        let ids = |part: &Part| {
            part.faces
                .iter()
                .map(|f| f.embedding[0])
                .collect::<Vec<_>>()
        };
        assert_eq!(ids(&parts[0]), [2.0], "the faces nobody painted");
        assert_eq!(ids(&parts[1]), [3.0]);
        assert_eq!(ids(&parts[2]), [1.0]);
        assert_eq!(parts[0].cast, [Some(1)]);
        assert_eq!(parts[1].cast, [None]);
        assert_eq!(parts[2].cast, [Some(0)]);
    }
}
