use super::{Ctx, Face, Frame, Margin, MaskType, Result, Size, masks};
use crate::options::FileKey;
use crate::{
    faces::{Landmarks5, warp_face_by_landmark_5},
    imgops::{Border, Img, match_frame_color},
    infer::{self, Input},
    registry::Crop,
    swapper::paste_back,
};

pub fn run(ctx: &Ctx, frame: &mut Frame) -> Result<()> {
    for face in ctx.faces_for(&frame.img) {
        modify_age(ctx, &face, &mut frame.img)?;
    }
    Ok(())
}

fn tensor(img: &Img, mean: [f32; 3], std: [f32; 3]) -> (Vec<i64>, Vec<f32>) {
    (
        vec![1, 3, img.h as i64, img.w as i64],
        img.to_nchw(255.0, mean, std),
    )
}

fn modify_age(ctx: &Ctx, face: &Face, frame: &mut Img) -> Result<()> {
    let s = ctx.s;
    let model = ctx.model(&s.age_modifier.model)?;
    let unit = model.id.clone();
    let (mean, std) = (model.mean()?, model.standard_deviation()?);
    let (target_template, target_size) = model.crop(Crop::Target)?;
    let lm5 = &face.lm5_68;

    if s.age_modifier.model == "fran" {
        let (crop, affine) = warp_face_by_landmark_5(frame, lm5, target_template, target_size);
        let mut masks_list = ctx.standard_masks(&crop)?;
        masks_list.push(ctx.own_part(face, frame, &affine, crop.w, crop.h));
        let (shape, data) = tensor(&crop, mean, std);
        let age = face.mean_age();
        let direction: Vec<f32> = [age, age + f32::from(s.age_modifier.direction.get())]
            .iter()
            .map(|v| (v / 100.0).clamp(0.0, 1.0))
            .collect();
        let out = infer::run(
            ctx.engine,
            &unit,
            FileKey::AgeModifier,
            vec![
                Input::new("target", shape, data),
                Input::new("direction", vec![2], direction),
            ],
        )?;
        let o = &out[0];
        let (h, w) = o.height_width()?;
        let result = Img::from_planar(&o.data, w, h, |v, ch| {
            (v * std[ch] + mean[ch]).clamp(0.0, 1.0) * 255.0
        });
        paste_back(frame, &result, &masks::min_masks(&masks_list), &affine);
        return Ok(());
    }

    // styleganex_age: crop for the face, plus a wider crop that includes background
    let (extend_template, extend_size) = model.crop(Crop::TargetWithBackground)?;
    let (crop, affine) = warp_face_by_landmark_5(frame, lm5, target_template, target_size);
    let extend_lm5 = scale_landmark_5(lm5, 0.875);
    let (extend, extend_affine) =
        warp_face_by_landmark_5(frame, &extend_lm5, extend_template, extend_size);
    let extend_raw = extend.clone();

    let mut masks_list = vec![
        masks::box_mask(extend.w, extend.h, s.mask.blur.get(), Margin::default()),
        ctx.own_part(face, frame, &extend_affine, extend.w, extend.h),
    ];
    if s.mask.has(MaskType::Occlusion) {
        let occlusion = masks::occlusion_mask(ctx.engine, &crop, &s.mask)?;
        // Same (odd) matrix chain as the reference implementation: extend, then the inverse crop transform.
        let m = extend_affine.then(&affine.inverse());
        masks_list.push(occlusion.warp_affine(&m, extend_size.w, extend_size.h, Border::Constant));
    }

    let (cs, cd) = tensor(&crop, mean, std);
    let (es, ed) = tensor(&extend, mean, std);
    let direction = {
        let d = f32::from(s.age_modifier.direction.get());
        2.5 + (d + 100.0) / 200.0 * (-2.5 - 2.5)
    };
    let out = infer::run(
        ctx.engine,
        &unit,
        FileKey::AgeModifier,
        vec![
            Input::new("target", cs, cd),
            Input::new("target_with_background", es, ed),
            Input::new("direction", vec![], vec![direction]),
        ],
    )?;
    let o = &out[0];
    let (h, w) = o.height_width()?;
    let rendered = Img::from_planar(&o.data, w, h, |v, _| {
        ((v.clamp(-1.0, 1.0) + 1.0) / 2.0 * 255.0).trunc()
    });
    let out_size = Size::new(target_size.w * 4, target_size.h * 4);
    let rendered = rendered.resize_area_u8(out_size.w, out_size.h);
    let rendered = match_frame_color(&extend_raw, &rendered);
    let k = out_size.w as f64 / extend_size.w as f64;
    let extend_affine = extend_affine.scaled(k);
    let mask = masks::min_masks(&masks_list).resize(out_size.w, out_size.h);
    paste_back(frame, &rendered, &mask, &extend_affine);
    Ok(())
}

/// `scale_face_landmark_5`: scale the points about the nose.
pub fn scale_landmark_5(lm5: &Landmarks5, k: f64) -> Landmarks5 {
    let nose = lm5[2];
    lm5.map(|p| {
        [
            (p[0] - nose[0]) * k + nose[0],
            (p[1] - nose[1]) * k + nose[1],
        ]
    })
}
