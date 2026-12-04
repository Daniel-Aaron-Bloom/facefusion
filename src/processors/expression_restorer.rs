use super::{Ctx, ExpressionArea, Face, Frame, Img, Result, masks};
use crate::{faces::warp_face_by_landmark_5, live_portrait as lp, swapper::paste_back};
use std::collections::BTreeSet;

pub fn run(ctx: &Ctx, frame: &mut Frame) -> Result<()> {
    for face in ctx.faces_for(&frame.img) {
        restore(ctx, &face, &mut frame.img)?;
    }
    Ok(())
}

fn restore(ctx: &Ctx, face: &Face, temp: &mut Img) -> Result<()> {
    let s = ctx.s;
    let model = ctx.model(&s.expression_restorer.model)?;
    let (template, size) = (model.template()?, model.size()?);
    let unit = model.id.clone();
    let factor = s.expression_restorer.factor.fraction() * 1.2;

    let (target_crop, _) = warp_face_by_landmark_5(ctx.orig, &face.lm5_68, template, size);
    let (temp_crop, affine) = warp_face_by_landmark_5(temp, &face.lm5_68, template, size);
    let mut masks_list = ctx.standard_masks(&temp_crop)?;
    masks_list.push(ctx.own_part(face, temp, &affine, temp_crop.w, temp_crop.h));

    let shape = lp::input_shape(size);
    let temp_data = lp::prepare_crop(&temp_crop, size);
    let feature = lp::extract_feature(ctx.engine, &unit, temp_data.clone(), shape.clone())?;
    let target_expression = lp::extract_motion(
        ctx.engine,
        &unit,
        lp::prepare_crop(&target_crop, size),
        shape.clone(),
    )?
    .expression;
    let motion = lp::extract_motion(ctx.engine, &unit, temp_data, shape)?;

    let rotation = lp::rotation(motion.pitch, motion.yaw, motion.roll);
    let mut expression = target_expression;
    restrict_areas(
        &mut expression,
        &motion.expression,
        &s.expression_restorer.areas,
    );
    for (t, m) in expression
        .as_flattened_mut()
        .iter_mut()
        .zip(motion.expression.as_flattened())
    {
        *t = *t * factor + m * (1.0 - factor);
    }
    lp::limit_expression(&mut expression);

    let target_points = lp::motion_points(&motion, &rotation, &expression);
    let temp_points = lp::motion_points(&motion, &rotation, &motion.expression);
    let restored = lp::generate(ctx.engine, &unit, &feature, &target_points, &temp_points)?;
    paste_back(temp, &restored, &masks::min_masks(&masks_list), &affine);
    Ok(())
}

fn restrict_areas(target: &mut lp::Points, temp: &lp::Points, areas: &BTreeSet<ExpressionArea>) {
    let copy = |target: &mut lp::Points, rows: &[usize]| {
        for &r in rows {
            target[r] = temp[r];
        }
    };
    if !areas.contains(&ExpressionArea::UpperFace) {
        copy(target, &[1, 2, 6, 10, 11, 12, 13, 15, 16]);
    }
    if !areas.contains(&ExpressionArea::LowerFace) {
        copy(target, &[3, 7, 14, 17, 18, 19, 20]);
    }
    copy(target, &[0, 4, 5, 8, 9]);
}
