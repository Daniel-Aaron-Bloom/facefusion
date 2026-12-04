use super::{Ctx, Face, Frame, MaskType, Result, Size, masks};
use crate::options::FileKey;
use crate::{
    faces::warp_face_by_landmark_5,
    imgops::{Img, Mask, blend, histogram_difference, match_frame_color},
    infer::{self, Input},
    swapper::paste_back,
};

pub fn run(ctx: &Ctx, frame: &mut Frame) -> Result<()> {
    for face in ctx.faces_for(&frame.img) {
        swap(ctx, &face, &mut frame.img)?;
    }
    Ok(())
}

fn swap(ctx: &Ctx, face: &Face, frame: &mut Img) -> Result<()> {
    let s = ctx.s;
    let model = ctx.model(&s.deep_swapper.model)?;
    let unit = &model.id;

    // the DFM models are fixed-size; read the size off the loaded graph
    let shape = infer::input_shape(ctx.engine, unit, FileKey::DeepSwapper, "in_face:0")?;
    let model_size = Size::new(shape[2] as usize, shape[1] as usize);

    let (crop, affine) =
        warp_face_by_landmark_5(frame, &face.lm5_68, model.template()?, model_size);
    let crop_raw = crop.clone();
    let mut masks_list = vec![masks::box_mask(
        crop.w,
        crop.h,
        s.mask.blur.get(),
        s.mask.padding,
    )];
    if s.mask.has(MaskType::Occlusion) {
        masks_list.push(masks::occlusion_mask(ctx.engine, &crop, &s.mask)?);
    }

    // prepare_crop_frame: unsharp mask, 0..1, NHWC, and — unlike the other models — BGR order
    let blurred = crop.gaussian_blur(2.0);
    let mut sharp = crop;
    sharp
        .data
        .iter_mut()
        .zip(&blurred.data)
        .for_each(|(a, b)| *a = (*a * 1.75 - *b * 0.75).round().clamp(0.0, 255.0));
    let input: Vec<f32> = sharp
        .flip_channels()
        .data
        .iter()
        .map(|v| v / 255.0)
        .collect();

    let mut inputs = vec![Input::new(
        "in_face:0",
        vec![1, model_size.h as i64, model_size.w as i64, 3],
        input,
    )];
    if infer::has_input(ctx.engine, unit, FileKey::DeepSwapper, "morph_value:0")? {
        inputs.push(Input::new(
            "morph_value:0",
            vec![1],
            vec![s.deep_swapper.morph.fraction()],
        ));
    }
    let out = infer::run(ctx.engine, unit, FileKey::DeepSwapper, inputs)?;
    // outputs: target mask, face, source mask
    let (target_mask, face_out, source_mask) = (&out[0], &out[1], &out[2]);

    let mut swapped = Img::new(model_size.w, model_size.h);
    for (dst, src) in swapped.data.iter_mut().zip(&face_out.data) {
        *dst = (src * 255.0).clamp(0.0, 255.0).trunc();
    }
    let swapped = swapped.flip_channels();

    // conditional_match_frame_color
    let factor = histogram_difference(&crop_raw, &swapped);
    let swapped = blend(&swapped, &match_frame_color(&crop_raw, &swapped), factor);

    // prepare_crop_mask: min of both masks, erode twice, soften
    let mut m = Mask::new(model_size.w, model_size.h);
    for (i, v) in m.data.iter_mut().enumerate() {
        *v = source_mask.data[i].min(target_mask.data[i]).clamp(0.0, 1.0);
    }
    masks_list.push(m.erode_cross(2).gaussian_blur(6.25));

    if s.mask.has(MaskType::Area) {
        let lm = affine.map_points(&face.lm68);
        masks_list.push(masks::area_mask(swapped.w, swapped.h, &lm, &s.mask.areas));
    }
    if s.mask.has(MaskType::Region) {
        masks_list.push(masks::region_mask(ctx.engine, &swapped, &s.mask)?);
    }
    masks_list.push(ctx.own_part(face, frame, &affine, swapped.w, swapped.h));
    paste_back(frame, &swapped, &masks::min_masks(&masks_list), &affine);
    Ok(())
}
