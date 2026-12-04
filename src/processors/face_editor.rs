use super::{Ctx, Face, Frame, Img, Margin, Result, Settings, UnitId, masks};
use crate::options::FileKey;
use crate::{
    faces::warp_face_by_landmark_5,
    imgops::P2,
    infer::{self, Input},
    live_portrait as lp,
    swapper::paste_back,
};

pub fn run(ctx: &Ctx, frame: &mut Frame) -> Result<()> {
    for face in ctx.faces_for(&frame.img) {
        edit_face(ctx, &face, &mut frame.img)?;
    }
    Ok(())
}

fn edit_face(ctx: &Ctx, face: &Face, frame: &mut Img) -> Result<()> {
    let s = ctx.s;
    let model = ctx.model(&s.face_editor.model)?;
    let size = model.size()?;
    let unit = model.id.clone();

    let lm5 = super::age_modifier::scale_landmark_5(&face.lm5_68, 1.5);
    let (crop, affine) = warp_face_by_landmark_5(frame, &lm5, model.template()?, size);
    // the crop reaches over the faces nearby: they keep what they were given
    let mask = masks::min_masks(&[
        masks::box_mask(crop.w, crop.h, s.mask.blur.get(), Margin::default()),
        ctx.own_part(face, frame, &affine, crop.w, crop.h),
    ]);

    let shape = lp::input_shape(size);
    let data = lp::prepare_crop(&crop, size);
    let feature = lp::extract_feature(ctx.engine, &unit, data.clone(), shape.clone())?;
    let m = lp::extract_motion(ctx.engine, &unit, data, shape)?;

    let rotation = lp::rotation(m.pitch, m.yaw, m.roll);
    let target_points = lp::motion_points(&m, &rotation, &m.expression);

    let mut expression = m.expression;
    eye_gaze(s, &mut expression);
    mouth_grim(s.face_editor.mouth_grim.get(), &mut expression);
    mouth_position(s, &mut expression);
    mouth_pout(s.face_editor.mouth_pout.get(), &mut expression);
    mouth_purse(s.face_editor.mouth_purse.get(), &mut expression);
    mouth_smile(s.face_editor.mouth_smile.get(), &mut expression);
    eyebrow(s.face_editor.eyebrow_direction.get(), &mut expression);
    lp::limit_expression(&mut expression);

    let rot = head_rotation(s, &m);
    // motion_points @ R.T + expression, then scale and translate
    let mut source = lp::motion_points(&m, &rot, &expression);
    let eye = edit_eye_open(ctx, &unit, &target_points, &face.lm68)?;
    let lip = edit_lip_open(ctx, &unit, &target_points, &face.lm68)?;
    source
        .as_flattened_mut()
        .iter_mut()
        .zip(eye.as_flattened().iter().zip(lip.as_flattened()))
        .for_each(|(v, (e, l))| *v += e + l);

    let stitched = lp::to_points(
        &infer::run(
            ctx.engine,
            &unit,
            FileKey::Stitcher,
            vec![
                Input::new("source", vec![1, 21, 3], source.as_flattened().to_vec()),
                Input::new(
                    "target",
                    vec![1, 21, 3],
                    target_points.as_flattened().to_vec(),
                ),
            ],
        )?[0]
            .data,
    )?;
    let edited = lp::generate(ctx.engine, &unit, &feature, &stitched, &target_points)?;
    paste_back(frame, &edited, &mask, &affine);
    Ok(())
}

/// `numpy.interp(v, [-1, 1], [lo, hi])` with v clamped.
fn lerp(v: f32, lo: f32, hi: f32) -> f32 {
    lo + (v.clamp(-1.0, 1.0) + 1.0) / 2.0 * (hi - lo)
}

fn add(e: &mut lp::Points, point: usize, axis: usize, v: f32) {
    e[point][axis] += v;
}

fn eyebrow(v: f32, e: &mut lp::Points) {
    if v > 0.0 {
        add(e, 1, 1, lerp(v, -0.015, 0.015));
        add(e, 2, 1, -lerp(v, -0.020, 0.020));
    } else {
        add(e, 1, 0, -lerp(v, -0.015, 0.015));
        add(e, 2, 0, lerp(v, -0.020, 0.020));
        add(e, 1, 1, lerp(v, -0.005, 0.005));
        add(e, 2, 1, -lerp(v, -0.005, 0.005));
    }
}

fn eye_gaze(s: &Settings, e: &mut lp::Points) {
    let (h, v) = (
        s.face_editor.eye_gaze_horizontal.get(),
        s.face_editor.eye_gaze_vertical.get(),
    );
    if h > 0.0 {
        add(e, 11, 0, lerp(h, -0.015, 0.015));
        add(e, 15, 0, lerp(h, -0.020, 0.020));
    } else {
        add(e, 11, 0, lerp(h, -0.020, 0.020));
        add(e, 15, 0, lerp(h, -0.015, 0.015));
    }
    add(e, 1, 1, lerp(v, -0.0025, 0.0025));
    add(e, 2, 1, -lerp(v, -0.0025, 0.0025));
    add(e, 11, 1, -lerp(v, -0.010, 0.010));
    add(e, 13, 1, -lerp(v, -0.005, 0.005));
    add(e, 15, 1, -lerp(v, -0.010, 0.010));
    add(e, 16, 1, -lerp(v, -0.005, 0.005));
}

fn mouth_grim(v: f32, e: &mut lp::Points) {
    if v > 0.0 {
        add(e, 17, 2, -lerp(v, -0.005, 0.005));
        add(e, 19, 2, lerp(v, -0.01, 0.01));
        add(e, 20, 1, -lerp(v, -0.06, 0.06));
        add(e, 20, 2, -lerp(v, -0.03, 0.03));
    } else {
        add(e, 19, 1, -lerp(v, -0.05, 0.05));
        add(e, 19, 2, -lerp(v, -0.02, 0.02));
        add(e, 20, 2, -lerp(v, -0.03, 0.03));
    }
}

fn mouth_position(s: &Settings, e: &mut lp::Points) {
    let (h, v) = (
        s.face_editor.mouth_position_horizontal.get(),
        s.face_editor.mouth_position_vertical.get(),
    );
    add(e, 19, 0, lerp(h, -0.05, 0.05));
    add(e, 20, 0, lerp(h, -0.04, 0.04));
    if v > 0.0 {
        add(e, 19, 1, -lerp(v, -0.04, 0.04));
        add(e, 20, 1, -lerp(v, -0.02, 0.02));
    } else {
        add(e, 19, 1, -lerp(v, -0.05, 0.05));
        add(e, 20, 1, -lerp(v, -0.04, 0.04));
    }
}

fn mouth_pout(v: f32, e: &mut lp::Points) {
    if v > 0.0 {
        add(e, 19, 1, -lerp(v, -0.022, 0.022));
        add(e, 19, 2, lerp(v, -0.025, 0.025));
        add(e, 20, 2, -lerp(v, -0.002, 0.002));
    } else {
        add(e, 19, 1, lerp(v, -0.022, 0.022));
        add(e, 19, 2, lerp(v, -0.025, 0.025));
        add(e, 20, 2, -lerp(v, -0.002, 0.002));
    }
}

fn mouth_purse(v: f32, e: &mut lp::Points) {
    if v > 0.0 {
        add(e, 19, 1, -lerp(v, -0.04, 0.04));
        add(e, 19, 2, -lerp(v, -0.02, 0.02));
    } else {
        add(e, 14, 1, -lerp(v, -0.02, 0.02));
        add(e, 17, 2, lerp(v, -0.01, 0.01));
        add(e, 19, 2, -lerp(v, -0.015, 0.015));
        add(e, 20, 2, -lerp(v, -0.002, 0.002));
    }
}

fn mouth_smile(v: f32, e: &mut lp::Points) {
    if v > 0.0 {
        add(e, 20, 1, -lerp(v, -0.015, 0.015));
        add(e, 14, 1, -lerp(v, -0.025, 0.025));
        add(e, 17, 1, lerp(v, -0.01, 0.01));
        add(e, 17, 2, lerp(v, -0.004, 0.004));
        add(e, 3, 1, -lerp(v, -0.0045, 0.0045));
        add(e, 7, 1, -lerp(v, -0.0045, 0.0045));
    } else {
        add(e, 14, 1, -lerp(v, -0.02, 0.02));
        add(e, 17, 1, lerp(v, -0.003, 0.003));
        add(e, 19, 1, lerp(v, -0.02, 0.02));
        add(e, 19, 2, -lerp(v, -0.005, 0.005));
        add(e, 20, 2, lerp(v, -0.01, 0.01));
        add(e, 3, 1, lerp(v, -0.0045, 0.0045));
        add(e, 7, 1, lerp(v, -0.0045, 0.0045));
    }
}

fn head_rotation(s: &Settings, m: &lp::Motion) -> [[f32; 3]; 3] {
    let pitch = m.pitch + lerp(s.face_editor.head_pitch.get(), 20.0, -20.0);
    let yaw = m.yaw + lerp(s.face_editor.head_yaw.get(), 60.0, -60.0);
    let roll = m.roll + lerp(s.face_editor.head_roll.get(), -15.0, 15.0);
    let (p, y, r) = lp::limit_angle((m.pitch, m.yaw, m.roll), (pitch, yaw, roll));
    lp::rotation(p, y, r)
}

fn ratio(lm: &[P2], top: usize, bottom: usize, left: usize, right: usize) -> f32 {
    let dist =
        |a: usize, b: usize| ((lm[a][0] - lm[b][0]).powi(2) + (lm[a][1] - lm[b][1]).powi(2)).sqrt();
    (dist(top, bottom) / (dist(left, right) + 1e-6)) as f32
}

fn retarget(
    ctx: &Ctx,
    unit: &UnitId,
    key: FileKey,
    points: &lp::Points,
    extra: &[f32],
    amount: f32,
) -> Result<lp::Points> {
    let mut input = points.as_flattened().to_vec();
    input.extend_from_slice(extra);
    let n = input.len() as i64;
    let out = infer::run(
        ctx.engine,
        unit,
        key,
        vec![Input::new("input", vec![1, n], input)],
    )?;
    lp::to_points(&out[0].data.iter().map(|v| v * amount).collect::<Vec<_>>())
}

fn edit_eye_open(ctx: &Ctx, unit: &UnitId, points: &lp::Points, lm68: &[P2]) -> Result<lp::Points> {
    let amount = ctx.s.face_editor.eye_open_ratio.get();
    if amount == 0.0 {
        return Ok([[0.0; 3]; 21]); // the retargeter output is scaled by |ratio|
    }
    let (l, r) = (ratio(lm68, 37, 40, 39, 36), ratio(lm68, 43, 46, 45, 42));
    retarget(
        ctx,
        unit,
        FileKey::EyeRetargeter,
        points,
        &[l, r, if amount < 0.0 { 0.0 } else { 0.6 }],
        amount.abs(),
    )
}

fn edit_lip_open(ctx: &Ctx, unit: &UnitId, points: &lp::Points, lm68: &[P2]) -> Result<lp::Points> {
    let amount = ctx.s.face_editor.lip_open_ratio.get();
    if amount == 0.0 {
        return Ok([[0.0; 3]; 21]);
    }
    let lip = ratio(lm68, 62, 66, 54, 48);
    retarget(
        ctx,
        unit,
        FileKey::LipRetargeter,
        points,
        &[lip, if amount < 0.0 { 0.0 } else { 1.0 }],
        amount.abs(),
    )
}
