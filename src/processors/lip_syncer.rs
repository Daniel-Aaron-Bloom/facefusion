use super::{
    Border, Ctx, Face, Frame, Img, LipSyncerKind, MaskArea, MaskType, Result, Size, Template, masks,
};
use crate::options::FileKey;
use crate::{
    audio,
    faces::{BBox, warp_face_by_bounding_box, warp_face_by_landmark_5},
    infer::{self, Input},
    swapper::paste_back,
};

pub fn run(ctx: &Ctx, frame: &mut Frame) -> Result<()> {
    for face in ctx.faces_for(&frame.img) {
        sync_lip(ctx, &face, &mut frame.img)?;
    }
    Ok(())
}

/// `prepare_audio_frame`: log-compress the mel frame into the range the models were trained on.
fn prepare_audio_frame(voice: &[f32], kind: LipSyncerKind, weight: f32) -> Vec<f32> {
    voice
        .iter()
        .map(|v| {
            let x = (v.max((-5.0f32 * 10f32.ln()).exp())).log10() * 1.6 + 3.2;
            let x = x.clamp(-4.0, 4.0);
            if kind == LipSyncerKind::Wav2lip {
                x * weight * 2.0
            } else {
                x
            }
        })
        .collect()
}

fn sync_lip(ctx: &Ctx, face: &Face, frame: &mut Img) -> Result<()> {
    let s = ctx.s;
    let model = ctx.model(&s.lip_syncer.model)?;
    let kind: LipSyncerKind = model.kind()?;
    let model_size = model.size()?;
    let unit = &model.id;

    let silent = audio::empty_frame();
    let voice = prepare_audio_frame(
        ctx.voice.unwrap_or(&silent),
        kind,
        s.lip_syncer.weight.get(),
    );
    let voice_shape = vec![1, 1, audio::MEL_FILTERS as i64, audio::AUDIO_STEP as i64];

    let (crop, affine) =
        warp_face_by_landmark_5(frame, &face.lm5_68, Template::Ffhq512, Size::square(512));
    let mut masks_list = Vec::new();
    if s.mask.has(MaskType::Occlusion) {
        masks_list.push(masks::occlusion_mask(ctx.engine, &crop, &s.mask)?);
    }

    let crop = match kind {
        LipSyncerKind::Edtalk => {
            masks_list.push(masks::box_mask(
                crop.w,
                crop.h,
                s.mask.blur.get(),
                s.mask.padding,
            ));
            let small = crop.resize_area_u8(model_size.w, model_size.h);
            let out = infer::run(
                ctx.engine,
                unit,
                FileKey::LipSyncer,
                vec![
                    Input::new("source", voice_shape, voice),
                    Input::new(
                        "target",
                        vec![1, 3, model_size.h as i64, model_size.w as i64],
                        small.to_nchw(255.0, [0.0; 3], [1.0; 3]),
                    ),
                    Input::new("weight", vec![1], vec![s.lip_syncer.weight.get()]),
                ],
            )?;
            let o = &out[0];
            let img = Img::from_planar(&o.data, model_size.w, model_size.h, |v, _| {
                (v.clamp(0.0, 1.0) * 255.0).trunc()
            });
            img.resize_cubic(512, 512)
        }
        LipSyncerKind::Wav2lip => {
            let lm = affine.map_points(&face.lm68);
            masks_list.push(masks::area_mask(
                crop.w,
                crop.h,
                &lm,
                &[MaskArea::LowerFace],
            ));
            let (area, area_matrix) =
                warp_face_by_bounding_box(&crop, BBox::enclosing(lm), model_size);
            // wav2lip takes OpenCV (BGR) input: the masked lower half stacked on the full face, 6 channels
            let bgr = area.flip_channels();
            let (w, h) = (model_size.w, model_size.h);
            let plane = w * h;
            let mut data = vec![0f32; 6 * plane];
            let (masked, full) = data.split_at_mut(3 * plane);
            for (i, px) in bgr.pixels().iter().enumerate() {
                let upper_half = i / w < h / 2;
                for (ch, v) in px.iter().enumerate() {
                    let v = v / 255.0;
                    masked[ch * plane + i] = if upper_half { v } else { 0.0 };
                    full[ch * plane + i] = v;
                }
            }
            let out = infer::run(
                ctx.engine,
                unit,
                FileKey::LipSyncer,
                vec![
                    Input::new("source", voice_shape, voice),
                    Input::new("target", vec![1, 6, h as i64, w as i64], data),
                ],
            )?;
            let o = &out[0];
            let lips = Img::from_planar(&o.data, w, h, |v, _| (v.clamp(0.0, 1.0) * 255.0).trunc());
            lips.flip_channels()
                .warp_affine(&area_matrix.inverse(), 512, 512, Border::Replicate)
        }
    };
    masks_list.push(ctx.own_part(face, frame, &affine, crop.w, crop.h));
    paste_back(frame, &crop, &masks::min_masks(&masks_list), &affine);
    Ok(())
}
