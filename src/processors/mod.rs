//! The processors other than the face swapper. Each takes a frame (plus an alpha mask) and returns
//! a new one; face processors work on faces detected in the original target frame, scaled to the
//! current working frame.

pub mod age_modifier;
pub mod background_remover;
pub mod deep_swapper;
pub mod expression_restorer;
pub mod face_debugger;
pub mod face_editor;
pub mod face_enhancer;
pub mod face_swapper;
pub mod frame_colorizer;
pub mod frame_enhancer;
pub mod lip_syncer;

use crate::error::CancellationToken;
use crate::model_name::{Family, Model};
use crate::{
    engine::Engine,
    faces::{BBox, Face},
    imgops::{Affine, Border, Image, Img, Mask, blend, lab_to_rgb, lab8_to_rgb, rgb_to_lab, rgb_to_lab8},
    masks,
    options::{
        ColorizerKind, DebuggerItem, ExpressionArea, LipSyncerKind, Margin, MaskArea, MaskType,
        Processor, RemoverKind, Rgba, Size, Template,
    },
    pipeline::Source,
    registry::{Registry, Unit},
    settings::Settings,
    unit_id::UnitId,
};
use anyhow::Result;
use std::sync::Arc;

pub struct Ctx<'a> {
    pub engine: &'a Engine,
    pub registry: &'a Registry,
    pub s: &'a Settings,
    /// The faces that can be swapped in.
    pub source: &'a Source,
    /// The untouched target frame the faces were detected on.
    pub orig: &'a Img,
    /// Selected faces, in `orig` coordinates.
    pub faces: &'a [Face],
    /// Every face found on the frame, in `orig` coordinates, the ones no processor works on too: the neighbours a face's
    /// crop must not be put back over.
    pub everyone: &'a [Face],
    /// The faces the face swapper swaps, which are `faces` unless target faces were picked.
    pub swap_faces: &'a [Face],
    /// The source face (an index into `source.identities`) each of `swap_faces` takes; `None`: the face is left alone.
    pub cast: &'a [Option<usize>],
    /// Mel frame (80×16) of the voice for this video frame; `None` means silence.
    pub voice: Option<&'a [f32]>,
    /// True once the user gave up on this run (checked between faces).
    pub cancel: &'a CancellationToken,
}

#[derive(Clone)]
pub struct Frame {
    pub img: Img,
    /// Single channel, 0..1. Anything below 1 becomes transparency in the output.
    pub mask: Mask,
}

impl Ctx<'_> {
    /// A processor's model from the registry: its id, files, templates and sizes.
    pub fn model<F: Family>(&self, model: &Model<F>) -> Result<&Unit> {
        self.registry.model(F::MODULE, model)
    }

    /// Faces scaled to the current working frame (`vision`'s `scale_face`).
    pub fn faces_for(&self, frame: &Img) -> Vec<Face> {
        self.scaled(self.faces, frame)
    }

    /// The faces to swap, scaled to the current working frame.
    pub fn swap_faces_for(&self, frame: &Img) -> Vec<Face> {
        self.scaled(self.swap_faces, frame)
    }

    fn scaled(&self, faces: &[Face], frame: &Img) -> Vec<Face> {
        let (kx, ky) = (
            frame.w as f64 / self.orig.w as f64,
            frame.h as f64 / self.orig.h as f64,
        );
        faces.iter().map(|f| scale_face(f, kx, ky)).collect()
    }

    /// The part of a `w`×`h` crop of `face` (scaled to `frame`) that is that face's, not one of its neighbours' (see
    /// [`masks::own_part`]). `affine` takes `frame` to the crop.
    pub fn own_part(&self, face: &Face, frame: &Img, affine: &Affine, w: usize, h: usize) -> Mask {
        masks::own_part(
            w,
            h,
            &affine.inverse(),
            &face.bbox,
            &self.neighbours(face, frame),
        )
    }

    /// The boxes of the frame's other faces than `face`, scaled to `frame`.
    pub fn neighbours(&self, face: &Face, frame: &Img) -> Vec<BBox> {
        self.scaled(self.everyone, frame)
            .into_iter()
            .filter(|other| !Arc::ptr_eq(&other.embedding, &face.embedding))
            .map(|other| other.bbox)
            .collect()
    }

    /// Box mask, plus the occluder when enabled — what the enhancer/editor/age/expression processors use.
    pub fn standard_masks(&self, crop: &Img) -> Result<Vec<Mask>> {
        let mut list = vec![masks::box_mask(
            crop.w,
            crop.h,
            self.s.mask.blur.get(),
            Margin::default(),
        )];
        if self.s.mask.has(MaskType::Occlusion) {
            list.push(masks::occlusion_mask(self.engine, crop, &self.s.mask)?);
        }
        Ok(list)
    }
}

pub fn scale_face(f: &Face, kx: f64, ky: f64) -> Face {
    let scale = |p: [f64; 2]| [p[0] * kx, p[1] * ky];
    let mut f = f.clone();
    f.lm5 = f.lm5.map(scale);
    f.lm5_68 = f.lm5_68.map(scale);
    f.lm68 = f.lm68.map(scale);
    f.bbox = f.bbox.scaled(kx, ky);
    f
}

/// Run one named processor over the frame.
pub fn apply(ctx: &Ctx, processor: Processor, frame: &mut Frame) -> Result<()> {
    match processor {
        Processor::AgeModifier => age_modifier::run(ctx, frame),
        Processor::BackgroundRemover => background_remover::run(ctx, frame),
        Processor::DeepSwapper => deep_swapper::run(ctx, frame),
        Processor::ExpressionRestorer => expression_restorer::run(ctx, frame),
        Processor::FaceDebugger => face_debugger::run(ctx, frame),
        Processor::FaceEditor => face_editor::run(ctx, frame),
        Processor::FaceEnhancer => face_enhancer::run(ctx, frame),
        Processor::FaceSwapper => face_swapper::run(ctx, frame),
        Processor::FrameColorizer => frame_colorizer::run(ctx, frame),
        Processor::FrameEnhancer => frame_enhancer::run(ctx, frame),
        Processor::LipSyncer => lip_syncer::run(ctx, frame),
    }
}
