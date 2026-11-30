//! Face masks. All masks are single-channel f32 images in 0..1.

use crate::options::FileKey;
use crate::{
    engine::Engine,
    imgops::{Img, Mask, P2},
    infer::{self, Input},
    options::{Margin, MaskArea, Module},
    settings::MaskSettings,
    unit_id::UnitId,
};
use anyhow::Result;

pub fn box_mask(w: usize, h: usize, blur: f32, padding: Margin) -> Mask {
    let blur_amount = (w as f32 * 0.5 * blur) as usize;
    let blur_area = (blur_amount / 2).max(1);
    let mut m = Mask::new(w, h);
    m.data.fill(1.0);
    let top = blur_area.max(h * padding.top as usize / 100);
    let bottom = blur_area.max(h * padding.bottom as usize / 100);
    let left = blur_area.max(w * padding.left as usize / 100);
    let right = blur_area.max(w * padding.right as usize / 100);
    for (y, row) in m.rows_mut().enumerate() {
        for (x, [value]) in row.iter_mut().enumerate() {
            if y < top || y >= h.saturating_sub(bottom) || x < left || x >= w.saturating_sub(right)
            {
                *value = 0.0;
            }
        }
    }
    if blur_amount > 0 {
        m.gaussian_blur(blur_amount as f64 * 0.25)
    } else {
        m
    }
}

fn soften(mask: &Mask) -> Mask {
    let mut m = mask.gaussian_blur(5.0);
    m.data
        .iter_mut()
        .for_each(|v| *v = (v.clamp(0.5, 1.0) - 0.5) * 2.0);
    m
}

pub fn occlusion_mask(engine: &Engine, crop: &Img, settings: &MaskSettings) -> Result<Mask> {
    let bgr = crop.flip_channels(); // the occluder was trained on OpenCV-ordered input
    let mut found = Vec::new();
    for model in settings.occluder_model.models() {
        let resized = bgr.resize(256, 256);
        let data: Vec<f32> = resized.data.iter().map(|v| v / 255.0).collect(); // NHWC
        let out = infer::run(
            engine,
            &UnitId::new(Module::FaceMasker, model),
            FileKey::FaceOccluder,
            vec![Input::new("input", vec![1, 256, 256, 3], data)],
        )?;
        let mut m = Mask::new(256, 256);
        m.data = out[0].data.iter().map(|v| v.clamp(0.0, 1.0)).collect();
        found.push(m.resize(crop.w, crop.h));
    }
    // several occluders must all agree that a pixel is visible
    Ok(soften(&min_masks(&found)))
}

/// The 68-point landmarks that outline each area.
const fn area_points(area: MaskArea) -> &'static [usize] {
    match area {
        MaskArea::UpperFace => &[
            0, 1, 2, 31, 32, 33, 34, 35, 14, 15, 16, 26, 25, 24, 23, 22, 21, 20, 19, 18, 17,
        ],
        MaskArea::LowerFace => &[3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 35, 34, 33, 32, 31],
        MaskArea::Mouth => &[
            48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67,
        ],
    }
}

/// Andrew's monotone chain: `convex_hull` builds the lower hull from the points in order and the upper one from
/// them in reverse.
fn extend_hull<'a>(hull: &mut Vec<(i64, i64)>, points: impl Iterator<Item = &'a (i64, i64)>) {
    let cross = |o: (i64, i64), a: (i64, i64), b: (i64, i64)| {
        (a.0 - o.0) * (b.1 - o.1) - (a.1 - o.1) * (b.0 - o.0)
    };
    let start = hull.len();
    for &p in points {
        while hull.len() >= start + 2 && cross(hull[hull.len() - 2], hull[hull.len() - 1], p) <= 0 {
            hull.pop();
        }
        hull.push(p);
    }
    hull.pop();
}

fn convex_hull(mut pts: Vec<(i64, i64)>) -> Vec<(i64, i64)> {
    pts.sort_unstable();
    pts.dedup();
    if pts.len() < 3 {
        return pts;
    }
    let mut hull = Vec::new();
    extend_hull(&mut hull, pts.iter());
    extend_hull(&mut hull, pts.iter().rev());
    hull
}

/// `landmark68` must already be in crop coordinates.
pub fn area_mask<'a>(
    w: usize,
    h: usize,
    landmark68: &[P2],
    areas: impl IntoIterator<Item = &'a MaskArea>,
) -> Mask {
    let idx: Vec<usize> = areas
        .into_iter()
        .flat_map(|&area| area_points(area))
        .copied()
        .collect();
    let hull = convex_hull(
        idx.iter()
            .map(|&i| (landmark68[i][0] as i64, landmark68[i][1] as i64))
            .collect(),
    );
    let mut m = Mask::new(w, h);
    if hull.len() >= 3 {
        let edges: Vec<_> = hull.iter().zip(hull.iter().cycle().skip(1)).collect();
        for (y, row) in m.rows_mut().enumerate() {
            for (x, [value]) in row.iter_mut().enumerate() {
                let (px, py) = (x as i64, y as i64);
                if edges
                    .iter()
                    .all(|(a, b)| (b.0 - a.0) * (py - a.1) - (b.1 - a.1) * (px - a.0) >= 0)
                {
                    *value = 1.0;
                }
            }
        }
    }
    soften(&m)
}

pub fn region_mask(engine: &Engine, crop: &Img, settings: &MaskSettings) -> Result<Mask> {
    let resized = crop.resize(512, 512); // RGB
    let data = resized.to_nchw(255.0, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]);
    let out = infer::run(
        engine,
        &UnitId::new(Module::FaceMasker, settings.parser_model),
        FileKey::FaceParser,
        vec![Input::new("input", vec![1, 3, 512, 512], data)],
    )?;
    let classes = out[0].shape[1] as usize;
    let plane = 512 * 512;
    let wanted: Vec<usize> = settings.regions.iter().map(|r| r.class_id()).collect();
    let mut m = Mask::new(512, 512);
    for (i, value) in m.data.iter_mut().enumerate() {
        let best = infer::argmax_class(&out[0].data, classes, plane, i);
        *value = if wanted.contains(&best) { 1.0 } else { 0.0 };
    }
    Ok(soften(&m.resize(crop.w, crop.h)))
}

pub fn min_masks(masks: &[Mask]) -> Mask {
    let mut out = masks[0].clone();
    for m in &masks[1..] {
        out.data
            .iter_mut()
            .zip(&m.data)
            .for_each(|(a, b)| *a = a.min(*b));
    }
    out.data.iter_mut().for_each(|v| *v = v.clamp(0.0, 1.0));
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn box_mask_is_zero_at_edges_and_one_in_middle() {
        let m = box_mask(64, 64, 0.3, Margin::default());
        assert!(m.data[0] < 0.05);
        assert!(m.data[32 * 64 + 32] > 0.95);
    }

    #[test]
    fn convex_hull_of_square_with_inner_point() {
        let hull = convex_hull(vec![(0, 0), (10, 0), (10, 10), (0, 10), (5, 5)]);
        assert_eq!(hull.len(), 4);
    }
}
