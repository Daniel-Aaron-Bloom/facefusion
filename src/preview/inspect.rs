//! What the face models see in the pictures a preview looks at, so the UI can draw the faces and let the user say
//! which source face goes on which target face. Positions are fractions of the picture (0..1), whatever size it is
//! shown at.

use super::{
    Decoded, Inputs, decode, decode_sources, detect_source_faces, to_data_url, wait_for_sources,
    wait_for_uploads,
};
use crate::{
    AppState,
    client_id::ClientId,
    error::CancellationToken,
    faces::{self, BBox, Face},
    pipeline::{self, Selection, Source},
    processors::Frame,
    settings::Settings,
};
use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::sync::Arc;

/// What to look at: the source images and, if there is one yet, the target (a frame of it, for a video).
#[derive(Deserialize)]
pub struct Request {
    pub source_ids: Vec<ClientId>,
    #[serde(default)]
    pub target_id: Option<ClientId>,
    pub settings: Settings,
    #[serde(default)]
    pub frame: u64,
}

#[derive(Serialize)]
pub struct Report {
    /// How many source faces there are to choose from, `A` to the one before this.
    identities: usize,
    /// The face images among the sources, in the order `source_face_picks` counts them.
    sources: Vec<SourceImage>,
    /// What is in the previewed frame (none while there is no target).
    target: Option<Target>,
}

#[derive(Serialize)]
struct SourceImage {
    id: ClientId,
    /// The size of the picture the fractions are of (it is what the browser has, scaled).
    w: usize,
    h: usize,
    /// Every face found, left to right: the order `source_face_picks` counts them in.
    faces: Vec<SourceFace>,
}

#[derive(Serialize)]
struct SourceFace {
    bbox: [f32; 4],
    /// The source face it is part of, if it is used at all.
    identity: Option<usize>,
}

#[derive(Serialize)]
struct Target {
    w: usize,
    h: usize,
    /// The picture the faces are in, for a video frame (a still is on the client already).
    image: Option<String>,
    faces: Vec<TargetFace>,
}

#[derive(Serialize)]
struct TargetFace {
    bbox: [f32; 4],
    /// Whether the face filters (gender, race, age) leave the face out: it is as good as not there.
    filtered: bool,
    /// Whether the face is processed: the face selector says so, or it was painted (which is what every processor
    /// but the face swapper follows).
    selected: bool,
    /// The face's number, which `source_face_assignments` refers to: the painted target face it is like, or, while
    /// none are painted, its place among the faces the face selector processes. Faces the face swapper does not
    /// work on have none.
    number: Option<usize>,
    /// The source face it takes: `None` when it is left alone.
    source: Option<usize>,
}

fn fractions(bbox: BBox, w: usize, h: usize) -> [f32; 4] {
    let clamp = |v: f64| v.clamp(0.0, 1.0) as f32;
    [
        clamp(bbox.x1 / w as f64),
        clamp(bbox.y1 / h as f64),
        clamp(bbox.x2 / w as f64),
        clamp(bbox.y2 / h as f64),
    ]
}

/// Look at the pictures of `req`: the faces in the sources and in the previewed frame, and who is cast as whom.
pub async fn inspect(app: Arc<AppState>, req: Request) -> Result<Report> {
    let units = req.settings.face_core_units();
    app.readiness.ensure(units.clone());
    app.readiness.wait_ready(&units).await?;

    let Some(target_id) = req.target_id.clone() else {
        // nothing to swap onto yet: the source faces are all there is to see
        let (paths, _) = wait_for_sources(&app, &req.source_ids).await?;
        let sources = decode_sources(&app, &paths).await?;
        let settings = req.settings;
        return tokio::task::spawn_blocking(move || {
            let source = pipeline::detect_identities(
                |id, img| detect_source_faces(&app, &settings, id, img),
                &settings,
                &sources
                    .iter()
                    .map(|(id, d)| (id.clone(), d.img.clone()))
                    .collect::<Vec<_>>(),
                &CancellationToken::new(),
            )?;
            Ok(Report {
                identities: source.identities.len(),
                sources: source_images(&source, &sources),
                target: None,
            })
        })
        .await?;
    };
    let uploads = wait_for_uploads(&app, &req.source_ids, &target_id).await?;
    let (target, sources) = decode(&app, &target_id, req.frame, &uploads).await?;
    let inputs = Inputs {
        app,
        settings: req.settings,
        target_id,
        target_path: uploads.target,
        target,
        frame: req.frame,
        sources,
        audio: None,
        cancel: CancellationToken::new(),
    };
    tokio::task::spawn_blocking(move || report(&inputs)).await?
}

/// The faces of each source image, and the source face each is part of.
fn source_images(source: &Source, sources: &[(ClientId, Decoded)]) -> Vec<SourceImage> {
    sources
        .iter()
        .zip(&source.seen)
        .enumerate()
        .map(|(image, ((id, decoded), found))| SourceImage {
            id: id.clone(),
            w: decoded.img.w,
            h: decoded.img.h,
            faces: found
                .iter()
                .enumerate()
                .map(|(face, f)| SourceFace {
                    bbox: fractions(f.bbox, decoded.img.w, decoded.img.h),
                    identity: source.identities.iter().position(|identity| {
                        identity
                            .origins
                            .iter()
                            .any(|o| (o.image, o.face) == (image, face))
                    }),
                })
                .collect(),
        })
        .collect()
}

fn report(inputs: &Inputs) -> Result<Report> {
    let source = pipeline::detect_identities(
        |id, img| inputs.detect_source_faces(id, img),
        &inputs.settings,
        &inputs.source_images(),
        &inputs.cancel,
    )?;
    let identities = source.identities.len();
    let sources = source_images(&source, &inputs.sources);

    let prepared = inputs.find_target_faces(source)?;
    let selection = Selection::of(
        &inputs.settings,
        &prepared.source,
        prepared.detected.to_vec(),
        prepared.reference.as_deref(),
        &prepared.targets,
    );
    let (w, h) = (inputs.target.img.w, inputs.target.img.h);
    let kept = faces::filter_faces(
        prepared.detected.to_vec(),
        prepared.source.first_face(),
        &inputs.settings.selector,
    );
    let faces = prepared
        .detected
        .iter()
        .map(|face| {
            let is = |f: &Face| Arc::ptr_eq(&f.embedding, &face.embedding);
            let swapped = selection.swap_faces.iter().position(is);
            TargetFace {
                filtered: !kept
                    .iter()
                    .any(|f| Arc::ptr_eq(&f.embedding, &face.embedding)),
                bbox: fractions(face.bbox, w, h),
                selected: selection.faces.iter().any(is),
                number: swapped.and_then(|i| selection.numbers[i]),
                source: swapped.and_then(|i| selection.cast[i]),
            }
        })
        .collect();
    let image = if inputs.is_video() {
        let Decoded { img, mask } = inputs.target.clone();
        let frame = Frame {
            img: (*img).clone(),
            mask: (*mask).clone(),
        };
        Some(to_data_url(&frame, 80)?)
    } else {
        None
    };
    Ok(Report {
        identities,
        sources,
        target: Some(Target { w, h, image, faces }),
    })
}
