//! LivePortrait helpers shared by the expression restorer and the face editor.

use crate::options::FileKey;
use crate::{
    engine::Engine,
    imgops::Img,
    infer::{self, Input},
    live_portrait_tables::{EXPRESSION_MAX, EXPRESSION_MIN},
    options::Size,
    unit_id::UnitId,
};
use anyhow::{Result, anyhow};

/// The 21 keypoints LivePortrait works with, each `[x, y, z]`; also the layout of its expression.
pub type Points = [[f32; 3]; 21];

/// The flat list a model returns (21 × 3 values) as keypoints.
pub fn to_points(flat: &[f32]) -> Result<Points> {
    let rows = flat.as_chunks::<3>().0;
    Points::try_from(rows).map_err(|_| {
        anyhow!(
            "expected 21 keypoints, the model returned {} values",
            flat.len()
        )
    })
}

pub struct Motion {
    pub pitch: f32,
    pub yaw: f32,
    pub roll: f32,
    pub scale: f32,
    pub translation: [f32; 3],
    pub expression: Points,
    pub points: Points,
}

/// `Rotation.from_euler('xyz', [pitch, yaw, roll], degrees = True)`: extrinsic x, then y, then z → R = Rz·Ry·Rx.
pub fn rotation(pitch: f32, yaw: f32, roll: f32) -> [[f32; 3]; 3] {
    let (sx, cx) = pitch.to_radians().sin_cos();
    let (sy, cy) = yaw.to_radians().sin_cos();
    let (sz, cz) = roll.to_radians().sin_cos();
    [
        [cz * cy, cz * sy * sx - sz * cx, cz * sy * cx + sz * sx],
        [sz * cy, sz * sy * sx + cz * cx, sz * sy * cx - cz * sx],
        [-sy, cy * sx, cy * cx],
    ]
}

/// `scale * (points @ R.T + expression) + translation`
pub fn motion_points(m: &Motion, r: &[[f32; 3]; 3], expression: &Points) -> Points {
    let mut out = [[0.0; 3]; 21];
    for ((dst, p), e) in out.iter_mut().zip(&m.points).zip(expression) {
        for (row, value) in dst.iter_mut().enumerate() {
            let rotated = r[row][0] * p[0] + r[row][1] * p[1] + r[row][2] * p[2];
            *value = m.scale * (rotated + e[row]) + m.translation[row];
        }
    }
    out
}

pub fn limit_expression(expression: &mut Points) {
    for (v, (lo, hi)) in expression
        .as_flattened_mut()
        .iter_mut()
        .zip(EXPRESSION_MIN.iter().zip(&EXPRESSION_MAX))
    {
        *v = v.clamp(*lo, *hi);
    }
}

pub fn limit_angle(target: (f32, f32, f32), output: (f32, f32, f32)) -> (f32, f32, f32) {
    let limits = |v: f32, lo: f32, hi: f32| {
        if v < 0.0 {
            (v.min(lo), hi)
        } else {
            (lo, v.max(hi))
        }
    };
    let (pl, ph) = limits(target.0, -30.0, 30.0);
    let (yl, yh) = limits(target.1, -60.0, 60.0);
    let (rl, rh) = limits(target.2, -20.0, 20.0);
    (
        output.0.clamp(pl, ph),
        output.1.clamp(yl, yh),
        output.2.clamp(rl, rh),
    )
}

/// Resize a crop (`INTER_AREA`) to half the model size and make it a 0..1 RGB tensor, as LivePortrait expects.
pub fn prepare_crop(crop: &Img, model_size: Size) -> Vec<f32> {
    crop.resize_area_u8(model_size.w / 2, model_size.h / 2)
        .to_nchw(255.0, [0.0; 3], [1.0; 3])
}

pub fn input_shape(model_size: Size) -> Vec<i64> {
    vec![1, 3, (model_size.h / 2) as i64, (model_size.w / 2) as i64]
}

pub fn extract_feature(
    engine: &Engine,
    unit: &UnitId,
    crop: Vec<f32>,
    shape: Vec<i64>,
) -> Result<infer::Output> {
    Ok(infer::run(
        engine,
        unit,
        FileKey::FeatureExtractor,
        vec![Input::new("input", shape, crop)],
    )?
    .remove(0))
}

pub fn extract_motion(
    engine: &Engine,
    unit: &UnitId,
    crop: Vec<f32>,
    shape: Vec<i64>,
) -> Result<Motion> {
    let o = infer::run(
        engine,
        unit,
        FileKey::MotionExtractor,
        vec![Input::new("input", shape, crop)],
    )?;
    Ok(Motion {
        pitch: o[0].data[0],
        yaw: o[1].data[0],
        roll: o[2].data[0],
        scale: o[3].data[0],
        translation: [o[4].data[0], o[4].data[1], o[4].data[2]],
        expression: to_points(&o[5].data)?,
        points: to_points(&o[6].data)?,
    })
}

/// Run the generator and return the 0..255 RGB crop it renders.
pub fn generate(
    engine: &Engine,
    unit: &UnitId,
    feature: &infer::Output,
    source: &Points,
    target: &Points,
) -> Result<Img> {
    let out = infer::run(
        engine,
        unit,
        FileKey::Generator,
        vec![
            Input::new(
                "feature_volume",
                feature.shape.clone(),
                feature.data.clone(),
            ),
            Input::new("source", vec![1, 21, 3], source.as_flattened().to_vec()),
            Input::new("target", vec![1, 21, 3], target.as_flattened().to_vec()),
        ],
    )?;
    let o = &out[0];
    let (h, w) = o.height_width()?;
    // astype(uint8) truncates after the clip + scale
    Ok(Img::from_planar(&o.data, w, h, |v, _| {
        (v.clamp(0.0, 1.0) * 255.0).trunc()
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rotation_identity_and_roll() {
        let r = rotation(0.0, 0.0, 0.0);
        assert!((r[0][0] - 1.0).abs() < 1e-6 && r[0][1].abs() < 1e-6);
        let r = rotation(0.0, 0.0, 90.0); // roll = rotation about z
        assert!((r[1][0] - 1.0).abs() < 1e-6 && (r[0][1] + 1.0).abs() < 1e-6);
    }

    #[test]
    fn angle_limits_widen_for_extreme_targets() {
        assert_eq!(
            limit_angle((0.0, 0.0, 0.0), (50.0, 90.0, 30.0)),
            (30.0, 60.0, 20.0)
        );
        assert_eq!(limit_angle((0.0, 80.0, 0.0), (0.0, 90.0, 0.0)).1, 80.0);
    }
}
