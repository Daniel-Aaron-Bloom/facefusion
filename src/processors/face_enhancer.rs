use super::{Ctx, Face, Frame, Img, Result, blend, masks};
use crate::options::FileKey;
use crate::{
    infer::{self, Input},
    swapper::paste_back,
};

pub fn run(ctx: &Ctx, frame: &mut Frame) -> Result<()> {
    for face in ctx.faces_for(&frame.img) {
        enhance_face(ctx, &face, &mut frame.img)?;
    }
    Ok(())
}

fn enhance_face(ctx: &Ctx, face: &Face, frame: &mut Img) -> Result<()> {
    let s = ctx.s;
    let model = ctx.model(&s.face_enhancer.model)?;
    let unit = &model.id;
    let size = model.size()?;

    let (crop, affine) =
        crate::faces::warp_face_by_landmark_5(frame, &face.lm5_68, model.template()?, size);
    let mut masks_list = ctx.standard_masks(&crop)?;
    masks_list.push(ctx.own_part(face, frame, &affine, crop.w, crop.h));

    let data = crop.to_nchw(255.0, [0.5; 3], [0.5; 3]);
    let mut inputs = vec![Input::new(
        "input",
        vec![1, 3, size.h as i64, size.w as i64],
        data,
    )];
    // (CodeFormer also takes a fidelity weight, as a double)
    if infer::has_input(ctx.engine, unit, FileKey::FaceEnhancer, "weight")? {
        inputs.push(Input::new(
            "weight",
            vec![1],
            vec![f64::from(s.face_enhancer.weight.get())],
        ));
    }
    let out = infer::run(ctx.engine, unit, FileKey::FaceEnhancer, inputs)?;

    // clip(-1, 1) → (x + 1) / 2 → ×255 rounded, CHW → HWC
    let enhanced = Img::from_planar(&out[0].data, size.w, size.h, |v, _| {
        ((v.clamp(-1.0, 1.0) + 1.0) / 2.0 * 255.0).round()
    });
    let mask = masks::min_masks(&masks_list);
    // the picture as it was is only needed to mix the enhanced face with
    let factor = s.face_enhancer.blend.fraction();
    let before = (factor < 1.0).then(|| frame.clone());
    paste_back(frame, &enhanced, &mask, &affine);
    if let Some(before) = before {
        *frame = blend(&before, frame, factor);
    }
    Ok(())
}
