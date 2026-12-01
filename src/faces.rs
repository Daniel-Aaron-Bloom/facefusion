//! Face detection (single and multi-angle), landmarks, recognition, tracking and selection.

use crate::{
    engine::Engine,
    imgops::{Affine, Border, Img, P2},
    infer::{self, Input},
    options::{
        Angle, DetectorModel, Ensemble, FaceSelectorMode, FaceSelectorOrder, FileKey, Gender,
        LandmarkerModel, Module, Race, Size, Template,
    },
    settings::{FaceDetectorSettings, FaceSelectorSettings},
    unit_id::UnitId,
};
use anyhow::{Result, anyhow, bail};
use std::{collections::BTreeSet, sync::Arc};

/// The five points detectors (and `landmark_68_to_5`) give: eyes, nose tip, mouth corners.
pub type Landmarks5 = [P2; 5];
/// The full 68-point face outline.
pub type Landmarks68 = [P2; 68];

/// Models return flat lists; a count that is not what the layout needs is an error, not a panic later on.
fn fixed<const N: usize>(points: Vec<P2>, what: &str) -> Result<[P2; N]> {
    let found = points.len();
    points
        .try_into()
        .map_err(|_| anyhow!("{what} returned {found} landmarks, expected {N}"))
}

#[derive(Clone, Debug)]
pub struct Face {
    pub bbox: BBox,
    pub detector_score: f32,
    /// From the detector.
    pub lm5: Landmarks5,
    /// The five points again, derived from the 68 when the landmarker was trusted (else the same as `lm5`).
    pub lm5_68: Landmarks5,
    pub lm68: Landmarks68,
    /// Shared, so copying a face (scaling it, caching it, handing it to a worker) does not copy its identity.
    pub embedding: Arc<[f32]>,
    /// The same vector scaled to length 1.
    pub embedding_norm: Arc<[f32]>,
    pub gender: Option<Gender>,
    /// Half-open age bracket from the classifier, e.g. (20, 29) for `range(20, 29)`.
    pub age: Option<(u32, u32)>,
    pub race: Option<Race>,
}

impl Face {
    /// `numpy.mean(range(a, b))`
    pub fn mean_age(&self) -> f32 {
        self.age.map_or(0.0, |(a, b)| (a + b - 1) as f32 / 2.0)
    }
}

pub fn warp_template(template: Template) -> [P2; 5] {
    match template {
        Template::Arcface112V1 => [
            [0.35473214, 0.45658929],
            [0.64526786, 0.45658929],
            [0.50000000, 0.61154464],
            [0.37913393, 0.77687500],
            [0.62086607, 0.77687500],
        ],
        Template::Arcface112V2 => [
            [0.34191607, 0.46157411],
            [0.65653393, 0.45983393],
            [0.50022500, 0.64050536],
            [0.37097589, 0.82469196],
            [0.63151696, 0.82325089],
        ],
        Template::Arcface128 => [
            [0.36167656, 0.40387734],
            [0.63696719, 0.40235469],
            [0.50019687, 0.56044219],
            [0.38710391, 0.72160547],
            [0.61507734, 0.72034453],
        ],
        Template::DflWholeFace => [
            [0.35342266, 0.39285716],
            [0.62797622, 0.39285716],
            [0.48660713, 0.54017860],
            [0.38839287, 0.68750011],
            [0.59821427, 0.68750011],
        ],
        Template::Ffhq512 => [
            [0.37691676, 0.46864664],
            [0.62285697, 0.46912813],
            [0.50123859, 0.61331904],
            [0.39308822, 0.72541100],
            [0.61150205, 0.72490465],
        ],
        Template::Mtcnn512 => [
            [0.36562865, 0.46733799],
            [0.63305391, 0.46585885],
            [0.50019127, 0.61942959],
            [0.39032951, 0.77598822],
            [0.61178945, 0.77476328],
        ],
        Template::Styleganex384 => [
            [0.42353745, 0.52289879],
            [0.57725008, 0.52319972],
            [0.50123859, 0.61331904],
            [0.43364461, 0.68337652],
            [0.57015325, 0.68306005],
        ],
    }
}

pub fn matrix_by_landmark_5(lm5: &Landmarks5, template: Template, size: Size) -> Affine {
    let dst: Vec<P2> = warp_template(template)
        .iter()
        .map(|p| [p[0] * size.w as f64, p[1] * size.h as f64])
        .collect();
    Affine::similarity(lm5, &dst)
}

pub fn warp_face_by_landmark_5(
    frame: &Img,
    lm5: &Landmarks5,
    template: Template,
    size: Size,
) -> (Img, Affine) {
    let m = matrix_by_landmark_5(lm5, template, size);
    (frame.warp_affine(&m, size.w, size.h, Border::Replicate), m)
}

/// `warp_face_by_bounding_box`: map the box onto a `size` crop.
pub fn warp_face_by_bounding_box(frame: &Img, bbox: BBox, size: Size) -> (Img, Affine) {
    let (sx, sy) = (
        size.w as f64 / bbox.width().max(1e-6),
        size.h as f64 / bbox.height().max(1e-6),
    );
    let m = Affine::from_rows([sx, 0.0, -bbox.x1 * sx, 0.0, sy, -bbox.y1 * sy]);
    (frame.warp_affine(&m, size.w, size.h, Border::Constant), m)
}

/// A rectangle in picture coordinates: left, top, right and bottom edge.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BBox {
    pub x1: f64,
    pub y1: f64,
    pub x2: f64,
    pub y2: f64,
}

impl BBox {
    pub const fn new(x1: f64, y1: f64, x2: f64, y2: f64) -> Self {
        Self { x1, y1, x2, y2 }
    }

    pub fn width(&self) -> f64 {
        self.x2 - self.x1
    }

    pub fn height(&self) -> f64 {
        self.y2 - self.y1
    }

    pub fn area(&self) -> f64 {
        self.width() * self.height()
    }

    pub fn centre(&self) -> P2 {
        [(self.x1 + self.x2) / 2.0, (self.y1 + self.y2) / 2.0]
    }

    /// The same rectangle with its edges in order (a detector may give the corners the other way round).
    pub fn ordered(self) -> Self {
        Self::new(
            self.x1.min(self.x2),
            self.y1.min(self.y2),
            self.x1.max(self.x2),
            self.y1.max(self.y2),
        )
    }

    /// The smallest rectangle holding all the points.
    pub fn enclosing(points: impl IntoIterator<Item = P2>) -> Self {
        points
            .into_iter()
            .fold(Self::new(f64::MAX, f64::MAX, f64::MIN, f64::MIN), |b, p| {
                Self::new(
                    b.x1.min(p[0]),
                    b.y1.min(p[1]),
                    b.x2.max(p[0]),
                    b.y2.max(p[1]),
                )
            })
    }

    /// Moved by `(dx, dy)`.
    pub fn shifted(self, dx: f64, dy: f64) -> Self {
        Self::new(self.x1 + dx, self.y1 + dy, self.x2 + dx, self.y2 + dy)
    }

    /// With the x coordinates multiplied by `kx` and the y coordinates by `ky`.
    pub fn scaled(self, kx: f64, ky: f64) -> Self {
        Self::new(self.x1 * kx, self.y1 * ky, self.x2 * kx, self.y2 * ky)
    }

    /// `self` at `1 - factor` plus `other` at `factor`, edge by edge.
    pub fn lerp(self, other: Self, factor: f64) -> Self {
        let mix = |a: f64, b: f64| a * (1.0 - factor) + b * factor;
        Self::new(
            mix(self.x1, other.x1),
            mix(self.y1, other.y1),
            mix(self.x2, other.x2),
            mix(self.y2, other.y2),
        )
    }

    /// Intersection over union: 1 for the same rectangle, 0 for rectangles that do not touch.
    pub fn overlap(&self, other: &Self) -> f64 {
        let w = (self.x2.min(other.x2) - self.x1.max(other.x1)).max(0.0);
        let h = (self.y2.min(other.y2) - self.y1.max(other.y1)).max(0.0);
        let intersection = w * h;
        let union = self.area() + other.area() - intersection;
        if union > 0.0 {
            intersection / union
        } else {
            0.0
        }
    }
}

/* ---------------- detection ---------------- */

/// One candidate face as a detector reports it.
#[derive(Clone, Copy, Debug)]
struct Detection {
    bbox: BBox,
    score: f32,
    lm5: Landmarks5,
}

/// How a detector wants its input scaled.
#[derive(Clone, Copy)]
enum InputRange {
    /// 0..1
    Unit,
    /// -1..1 (`(v - 127.5) / 128`)
    Signed,
    /// 0..255, as the picture is.
    Bytes,
}

/// `restrict_frame` + zero padding into the detector canvas, in BGR order like the models expect.
fn prepare_detect(frame: &Img, size: Size) -> (Vec<f32>, f64, f64) {
    let scale = if frame.h > size.h || frame.w > size.w {
        (size.h as f64 / frame.h as f64).min(size.w as f64 / frame.w as f64)
    } else {
        1.0
    };
    let temp = if scale < 1.0 {
        frame.resize(
            (frame.w as f64 * scale) as usize,
            (frame.h as f64 * scale) as usize,
        )
    } else {
        frame.clone()
    };
    let (ratio_w, ratio_h) = (
        frame.w as f64 / temp.w as f64,
        frame.h as f64 / temp.h as f64,
    );
    let bgr = temp.flip_channels();
    let plane = size.w * size.h;
    let mut out = vec![0.0f32; plane * 3];
    for (ch, channel) in out.chunks_exact_mut(plane).enumerate() {
        for (dst, src) in channel.chunks_exact_mut(size.w).zip(bgr.rows()) {
            for (d, px) in dst.iter_mut().zip(src) {
                *d = px[ch];
            }
        }
    }
    (out, ratio_w, ratio_h)
}

fn normalize(data: &mut [f32], range: InputRange) {
    match range {
        InputRange::Signed => data.iter_mut().for_each(|v| *v = (*v - 127.5) / 128.0),
        InputRange::Unit => data.iter_mut().for_each(|v| *v /= 255.0),
        InputRange::Bytes => {}
    }
}

/// Anchor centres exactly as `face_helper.create_static_anchors` lays them out.
fn anchors(stride: usize, per_cell: usize, h: usize, w: usize) -> Vec<P2> {
    let mut out = Vec::with_capacity(h * w * per_cell);
    for i in 0..w {
        for j in 0..h {
            for _ in 0..per_cell {
                out.push([(j * stride) as f64, (i * stride) as f64]);
            }
        }
    }
    out
}

fn detect(
    engine: &Engine,
    frame: &Img,
    s: &FaceDetectorSettings,
    model: DetectorModel,
) -> Result<Vec<Detection>> {
    let size = s.size;
    let (mut data, rw, rh) = prepare_detect(frame, size);
    let unit = UnitId::new(Module::FaceDetector, model);
    let mut found = Vec::new();
    let shape = vec![1, 3, size.h as i64, size.w as i64];
    let threshold = s.score.get();

    match model {
        DetectorModel::YoloFace => {
            normalize(&mut data, InputRange::Unit);
            let out = infer::run(
                engine,
                &unit,
                FileKey::from(model),
                vec![Input::new("input", shape, data)],
            )?;
            // [1, 20, N] -> rows of N candidates, 20 values each (cx, cy, w, h, score, 5×(x, y, conf))
            let n = out[0].shape[2] as usize;
            let v = &out[0].data;
            for i in 0..n {
                let score = v[4 * n + i];
                if score <= threshold {
                    continue;
                }
                let (cx, cy, w, h) = (
                    f64::from(v[i]),
                    f64::from(v[n + i]),
                    f64::from(v[2 * n + i]),
                    f64::from(v[3 * n + i]),
                );
                found.push(Detection {
                    bbox: BBox::new(
                        (cx - w / 2.0) * rw,
                        (cy - h / 2.0) * rh,
                        (cx + w / 2.0) * rw,
                        (cy + h / 2.0) * rh,
                    ),
                    score,
                    lm5: std::array::from_fn(|k| {
                        [
                            f64::from(v[(5 + 3 * k) * n + i]) * rw,
                            f64::from(v[(6 + 3 * k) * n + i]) * rh,
                        ]
                    }),
                });
            }
        }
        DetectorModel::Retinaface | DetectorModel::Scrfd => {
            normalize(&mut data, InputRange::Signed);
            let out = infer::run(
                engine,
                &unit,
                FileKey::from(model),
                vec![Input::new("input", shape, data)],
            )?;
            for (index, stride) in [8usize, 16, 32].into_iter().enumerate() {
                let scores = &out[index].data;
                let boxes = &out[index + 3].data;
                let lms = &out[index + 6].data;
                let anchor = anchors(stride, 2, size.h / stride, size.w / stride);
                for (k, a) in anchor.iter().enumerate() {
                    if k >= scores.len() || scores[k] < threshold {
                        continue;
                    }
                    let st = stride as f64;
                    let d = &boxes[k * 4..k * 4 + 4];
                    let l = &lms[k * 10..k * 10 + 10];
                    found.push(Detection {
                        bbox: BBox::new(
                            (a[0] - f64::from(d[0]) * st) * rw,
                            (a[1] - f64::from(d[1]) * st) * rh,
                            (a[0] + f64::from(d[2]) * st) * rw,
                            (a[1] + f64::from(d[3]) * st) * rh,
                        ),
                        score: scores[k],
                        lm5: std::array::from_fn(|p| {
                            [
                                (a[0] + f64::from(l[p * 2]) * st) * rw,
                                (a[1] + f64::from(l[p * 2 + 1]) * st) * rh,
                            ]
                        }),
                    });
                }
            }
        }
        DetectorModel::Yunet => {
            normalize(&mut data, InputRange::Bytes);
            let out = infer::run(
                engine,
                &unit,
                FileKey::from(model),
                vec![Input::new("input", shape, data)],
            )?;
            for (index, stride) in [8usize, 16, 32].into_iter().enumerate() {
                let (cls, obj, bbox, kps) = (
                    &out[index].data,
                    &out[index + 3].data,
                    &out[index + 6].data,
                    &out[index + 9].data,
                );
                let anchor = anchors(stride, 1, size.h / stride, size.w / stride);
                let st = stride as f64;
                for (k, a) in anchor.iter().enumerate() {
                    let score = cls[k] * obj[k];
                    if score < threshold {
                        continue;
                    }
                    let b = &bbox[k * 4..k * 4 + 4];
                    let (cx, cy) = (f64::from(b[0]) * st + a[0], f64::from(b[1]) * st + a[1]);
                    let (bw, bh) = (f64::from(b[2]).exp() * st, f64::from(b[3]).exp() * st);
                    let l = &kps[k * 10..k * 10 + 10];
                    found.push(Detection {
                        bbox: BBox::new(
                            (cx - bw / 2.0) * rw,
                            (cy - bh / 2.0) * rh,
                            (cx + bw / 2.0) * rw,
                            (cy + bh / 2.0) * rh,
                        ),
                        score,
                        lm5: std::array::from_fn(|p| {
                            [
                                (f64::from(l[p * 2]) * st + a[0]) * rw,
                                (f64::from(l[p * 2 + 1]) * st + a[1]) * rh,
                            ]
                        }),
                    });
                }
            }
        }
    }
    Ok(found)
}

/// Greedy IoU suppression, equivalent to `cv2.dnn.NMSBoxes`.
fn nms(candidates: &[Detection], score_threshold: f32, nms_threshold: f64) -> Vec<Detection> {
    let mut order: Vec<&Detection> = candidates
        .iter()
        .filter(|d| d.score >= score_threshold)
        .collect();
    order.sort_by(|a, b| b.score.total_cmp(&a.score));
    let mut keep: Vec<Detection> = Vec::new();
    for d in order {
        if !keep.iter().any(|k| d.bbox.overlap(&k.bbox) > nms_threshold) {
            keep.push(*d);
        }
    }
    keep
}

/* ---------------- landmarks ---------------- */

fn landmark_68_5(engine: &Engine, lm5: &Landmarks5) -> Result<Landmarks68> {
    let m = matrix_by_landmark_5(lm5, Template::Ffhq512, Size::square(1));
    let norm = m.map_points(lm5);
    let data: Vec<f32> = norm
        .iter()
        .flat_map(|p| [p[0] as f32, p[1] as f32])
        .collect();
    let out = infer::run(
        engine,
        &UnitId::new(Module::FaceLandmarker, "fan_68_5"),
        FileKey::Fan68From5,
        vec![Input::new("input", vec![1, 5, 2], data)],
    )?;
    let pts = fixed(
        out[0]
            .data
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| [f64::from(c[0]), f64::from(c[1])])
            .collect(),
        "fan_68_5",
    )?;
    Ok(m.inverse().map_points(&pts))
}

fn face_angle(lm68: &Landmarks68) -> Angle {
    Angle::nearest(
        (lm68[16][1] - lm68[0][1])
            .atan2(lm68[16][0] - lm68[0][0])
            .to_degrees(),
    )
}

fn rotation_and_size(angle: Angle, size: Size) -> (Affine, Size) {
    let (w, h) = (size.w as f64, size.h as f64);
    let rotation = Affine::rotation((w / 2.0, h / 2.0), f64::from(angle.degrees()));
    let (rw, rh) = rotation.bounds_of(w, h);
    // keep the rotated picture inside its box
    (
        rotation.then_translate((rw - w) * 0.5, (rh - h) * 0.5),
        Size::new(rw as usize, rh as usize),
    )
}

fn landmark_68_to_5(l: &Landmarks68) -> Landmarks5 {
    let mean = |r: std::ops::Range<usize>| {
        let n = r.len() as f64;
        let (x, y) = l[r]
            .iter()
            .fold((0.0, 0.0), |a, p| (a.0 + p[0], a.1 + p[1]));
        [x / n, y / n]
    };
    [mean(36..42), mean(42..48), l[30], l[48], l[54]]
}

fn interp(v: f32, lo: f32, hi: f32) -> f32 {
    ((v - lo) / (hi - lo)).clamp(0.0, 1.0)
}

fn detect_landmark(
    engine: &Engine,
    frame: &Img,
    bbox: &BBox,
    angle: Angle,
    model: LandmarkerModel,
) -> Result<(Landmarks68, f32)> {
    let size = Size::square(256);
    let longest = bbox.width().max(bbox.height()).max(1.0);
    match model {
        LandmarkerModel::Hrffa => {
            let w = size.w;
            let scale = w as f64 / (longest * 1.7);
            let tr = [
                (w as f64 - (bbox.x2 + bbox.x1) * scale) * 0.5,
                (w as f64 - (bbox.y2 + bbox.y1) * scale) * 0.5,
            ];
            let m = Affine::from_rows([scale, 0.0, tr[0], 0.0, scale, tr[1]]);
            let crop = frame.warp_affine(&m, w, w, Border::Constant);
            let data = crop.to_nchw(255.0, [0.5; 3], [0.5; 3]);
            let out = infer::run(
                engine,
                &UnitId::new(Module::FaceLandmarker, "hrffa"),
                FileKey::Hrffa,
                vec![Input::new("input", vec![1, 3, w as i64, w as i64], data)],
            )?;
            let pts = fixed(
                out[0]
                    .data
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|c| [f64::from(c[0]) * w as f64, f64::from(c[1]) * w as f64])
                    .collect(),
                model.as_str(),
            )?;
            Ok((m.inverse().map_points(&pts), 1.0))
        }
        LandmarkerModel::Dfan4 | LandmarkerModel::PeppaWutz => {
            let scale = 195.0 / longest;
            let tr = [
                (size.w as f64 - (bbox.x2 + bbox.x1) * scale) * 0.5,
                (size.h as f64 - (bbox.y2 + bbox.y1) * scale) * 0.5,
            ];
            let m = Affine::from_rows([scale, 0.0, tr[0], 0.0, scale, tr[1]]);
            let (rot, rot_size) = rotation_and_size(angle, size);
            let crop = frame.warp_affine(&m, size.w, size.h, Border::Constant);
            let crop = crop.warp_affine(&rot, rot_size.w, rot_size.h, Border::Constant);
            // These models take OpenCV (BGR) input; very dark crops get CLAHE first (in BGR order).
            let data = crate::imgops::optimize_contrast(&crop.flip_channels())
                .to_nchw(255.0, [0.0; 3], [1.0; 3]);
            let shape = vec![1, 3, rot_size.h as i64, rot_size.w as i64];
            let unit = UnitId::new(Module::FaceLandmarker, model);
            let out = infer::run(
                engine,
                &unit,
                FileKey::from(model),
                vec![Input::new("input", shape, data)],
            )?;
            let (pts, score): (Vec<P2>, f32) = if model == LandmarkerModel::Dfan4 {
                // outputs: landmarks [1,68,3], heatmaps [1,68,64,64]
                let pts = out[0]
                    .data
                    .as_chunks::<3>()
                    .0
                    .iter()
                    .map(|c| {
                        [
                            f64::from(c[0]) / 64.0 * 256.0,
                            f64::from(c[1]) / 64.0 * 256.0,
                        ]
                    })
                    .collect();
                let cells = 64 * 64;
                let mean = out[1]
                    .data
                    .chunks_exact(cells)
                    .map(|h| h.iter().copied().fold(f32::MIN, f32::max))
                    .sum::<f32>()
                    / 68.0;
                (pts, interp(mean, 0.0, 0.9))
            } else {
                let rows = out[0].data.as_chunks::<3>().0;
                let pts = rows
                    .iter()
                    .map(|c| {
                        [
                            f64::from(c[0]) / 64.0 * 256.0,
                            f64::from(c[1]) / 64.0 * 256.0,
                        ]
                    })
                    .collect();
                let mean = rows.iter().map(|c| c[2]).sum::<f32>() / rows.len() as f32;
                (pts, interp(mean, 0.0, 0.95))
            };
            let pts = rot.inverse().map_points(&fixed(pts, model.as_str())?);
            Ok((m.inverse().map_points(&pts), score))
        }
    }
}

/* ---------------- recognition ---------------- */

/// A face's identity as the recognizer returns it, and scaled to length 1.
struct Embeddings {
    raw: Arc<[f32]>,
    unit: Arc<[f32]>,
}

fn embed(engine: &Engine, frame: &Img, lm5: &Landmarks5) -> Result<Embeddings> {
    let (crop, _) = warp_face_by_landmark_5(frame, lm5, Template::Arcface112V2, Size::square(112));
    let data = crop.to_nchw(127.5, [1.0; 3], [1.0; 3]);
    let out = infer::run(
        engine,
        &UnitId::new(Module::FaceRecognizer, "arcface"),
        FileKey::FaceRecognizer,
        vec![Input::new("input", vec![1, 3, 112, 112], data)],
    )?;
    let (embedding, unit) =
        with_unit_length(infer::first(out, &UnitId::new(Module::FaceRecognizer, "arcface"))?.data);
    Ok(Embeddings {
        raw: embedding.into(),
        unit: unit.into(),
    })
}

/// An embedding together with the same vector scaled to length 1.
pub fn with_unit_length(embedding: Vec<f32>) -> (Vec<f32>, Vec<f32>) {
    let norm = embedding.iter().map(|v| v * v).sum::<f32>().sqrt();
    let unit = embedding.iter().map(|v| v / norm).collect();
    (embedding, unit)
}

/// What the fairface classifier says about a face.
struct Classification {
    gender: Gender,
    /// Half-open age bracket.
    age: (u32, u32),
    race: Race,
}

fn classify(engine: &Engine, frame: &Img, lm5: &Landmarks5) -> Result<Classification> {
    let (crop, _) = warp_face_by_landmark_5(frame, lm5, Template::Arcface112V2, Size::square(224));
    let data = crop.to_nchw(255.0, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]);
    let unit = UnitId::new(Module::FaceClassifier, "fairface");
    let out = infer::run_ids(
        engine,
        &unit,
        FileKey::FaceClassifier,
        vec![Input::new("input", vec![1, 3, 224, 224], data)],
    )?;
    // outputs are (race, gender, age) ids
    let [race, gender, age] = [0, 1, 2].map(|i| out.get(i).and_then(|ids| ids.first().copied()));
    let (Some(race), Some(gender), Some(age)) = (race, gender, age) else {
        bail!("{unit} returned fewer than three class ids")
    };
    let age = match age {
        0 => (0, 2),
        1 => (3, 9),
        2 => (10, 19),
        3 => (20, 29),
        4 => (30, 39),
        5 => (40, 49),
        6 => (50, 59),
        7 => (60, 69),
        _ => (70, 100),
    };
    let race = match race {
        1 => Race::Black,
        2 => Race::Latino,
        3 | 4 => Race::Asian,
        5 => Race::Indian,
        6 => Race::Arabic,
        _ => Race::White,
    };
    Ok(Classification {
        gender: if gender == 1 {
            Gender::Female
        } else {
            Gender::Male
        },
        age,
        race,
    })
}

/* ---------------- public API ---------------- */

/// `get_nms_threshold`: the more rotations are tried, the more duplicates of one face to merge.
fn nms_threshold(model: Ensemble<DetectorModel>, angles: usize) -> f64 {
    if model.is_many() {
        return 0.1;
    }
    match angles {
        2 => 0.3,
        3 => 0.2,
        4 => 0.1,
        _ => 0.4,
    }
}

/// `prepare_margin`: `[top, right, bottom, left]` in pixels, each setting 0..100 mapping to 0..50 % of that side.
fn margins(frame: &Img, s: &FaceDetectorSettings) -> [usize; 4] {
    let margin = s.margin;
    let side = |setting: u32, size: usize| {
        (size as f64 * (f64::from(setting.min(100)) / 100.0 * 0.5)) as usize
    };
    [
        side(margin.top, frame.h),
        side(margin.right, frame.w),
        side(margin.bottom, frame.h),
        side(margin.left, frame.w),
    ]
}

/// The detectors run on the frame with zero padding around it; boxes and landmarks are mapped back afterwards.
fn detect_with_margin(
    engine: &Engine,
    frame: &Img,
    s: &FaceDetectorSettings,
    models: &[DetectorModel],
) -> Result<Vec<Detection>> {
    let [top, right, bottom, left] = margins(frame, s);
    let padded;
    let input = if top + right + bottom + left == 0 {
        frame
    } else {
        let mut canvas = Img::new(frame.w + left + right, frame.h + top + bottom);
        canvas.paste(frame, left, top);
        padded = canvas;
        &padded
    };
    let mut all = Vec::new();
    for &model in models {
        all.extend(detect(engine, input, s, model)?);
    }
    let (dx, dy) = (left as f64, top as f64);
    for d in &mut all {
        d.bbox = d.bbox.ordered().shifted(-dx, -dy);
        d.lm5 = d.lm5.map(|p| [p[0] - dx, p[1] - dy]);
    }
    Ok(all)
}

/// `detect_faces_by_angle`: rotate the frame, detect, rotate the results back.
fn detect_by_angle(
    engine: &Engine,
    frame: &Img,
    s: &FaceDetectorSettings,
    models: &[DetectorModel],
    angle: Angle,
) -> Result<Vec<Detection>> {
    let (m, size) = rotation_and_size(angle, Size::new(frame.w, frame.h));
    let rotated = frame.warp_affine(&m, size.w, size.h, Border::Constant);
    let mut all = detect_with_margin(engine, &rotated, s, models)?;
    let inverse = m.inverse();
    for d in &mut all {
        let b = d.bbox;
        let corners = inverse.map_points(&[[b.x1, b.y1], [b.x2, b.y1], [b.x2, b.y2], [b.x1, b.y2]]);
        d.bbox = BBox::enclosing(corners);
        d.lm5 = inverse.map_points(&d.lm5);
    }
    Ok(all)
}

/// The faces in `frame`; with `with_attributes`, also their gender, age and race.
pub fn detect_faces(
    engine: &Engine,
    frame: &Img,
    s: &FaceDetectorSettings,
    with_attributes: bool,
) -> Result<Vec<Face>> {
    if s.score.get() <= 0.0 {
        return Ok(vec![]);
    }
    let models = s.model.models();
    let angles = if s.angles.is_empty() {
        BTreeSet::from([Angle::Deg0])
    } else {
        s.angles.clone()
    };
    let mut all = Vec::new();
    for angle in angles {
        all.extend(if angle == Angle::Deg0 {
            detect_with_margin(engine, frame, s, models)?
        } else {
            detect_by_angle(engine, frame, s, models, angle)?
        });
    }
    let keep = nms(&all, s.score.get(), nms_threshold(s.model, s.angles.len()));

    let mut faces = Vec::new();
    for Detection {
        bbox,
        score: detector_score,
        lm5,
    } in keep
    {
        let bbox = bbox.ordered();
        let lm68_5 = landmark_68_5(engine, &lm5)?;
        let angle = face_angle(&lm68_5);
        let (mut lm68, mut lm5_68, mut score) = (lm68_5, lm5, 0.0);

        if s.landmarker_score.get() > 0.0 {
            let mut results = Vec::new();
            for &m in s.landmarker_model.models() {
                results.push(detect_landmark(engine, frame, &bbox, angle, m)?);
            }
            let pick = usize::from(results.len() == 2 && results[0].1 <= results[1].1 - 0.2);
            (lm68, score) = results.swap_remove(pick);
        }
        if score > s.landmarker_score.get() {
            lm5_68 = landmark_68_to_5(&lm68);
        }
        let Embeddings {
            raw: embedding,
            unit: embedding_norm,
        } = embed(engine, frame, &lm5_68)?;
        let classified = if with_attributes {
            Some(classify(engine, frame, &lm5_68)?)
        } else {
            None
        };
        let (gender, age, race) = classified.map_or((None, None, None), |c| {
            (Some(c.gender), Some(c.age), Some(c.race))
        });
        faces.push(Face {
            bbox,
            detector_score,
            lm5,
            lm5_68,
            lm68,
            embedding,
            embedding_norm,
            gender,
            age,
            race,
        });
    }
    Ok(faces)
}

pub fn sort_faces(faces: &mut [Face], order: FaceSelectorOrder) {
    let area = |f: &Face| f.bbox.area();
    match order {
        FaceSelectorOrder::LeftRight => faces.sort_by(|a, b| a.bbox.x1.total_cmp(&b.bbox.x1)),
        FaceSelectorOrder::RightLeft => faces.sort_by(|a, b| b.bbox.x1.total_cmp(&a.bbox.x1)),
        FaceSelectorOrder::TopBottom => faces.sort_by(|a, b| a.bbox.y1.total_cmp(&b.bbox.y1)),
        FaceSelectorOrder::BottomTop => faces.sort_by(|a, b| b.bbox.y1.total_cmp(&a.bbox.y1)),
        FaceSelectorOrder::SmallLarge => faces.sort_by(|a, b| area(a).total_cmp(&area(b))),
        FaceSelectorOrder::LargeSmall => faces.sort_by(|a, b| area(b).total_cmp(&area(a))),
        FaceSelectorOrder::BestWorst => {
            faces.sort_by(|a, b| b.detector_score.total_cmp(&a.detector_score));
        }
        FaceSelectorOrder::WorstBest => {
            faces.sort_by(|a, b| a.detector_score.total_cmp(&b.detector_score));
        }
    }
}

pub fn face_distance(a: &Face, b: &Face) -> f32 {
    if Arc::ptr_eq(&a.embedding, &b.embedding) {
        return 0.0; // the same detection, however far it has been copied
    }
    let dot: f32 = a
        .embedding_norm
        .iter()
        .zip(b.embedding_norm.iter())
        .map(|(x, y)| x * y)
        .sum();
    (1.0 - dot) / 2.0 // numpy.interp(distance, [0, 2], [0, 1])
}

/// The faces that are what the gender, race and age filters of `s` ask for (`auto` means "like the source face").
pub fn filter_faces(
    mut faces: Vec<Face>,
    source: Option<&Face>,
    s: &FaceSelectorSettings,
) -> Vec<Face> {
    // with no source face to copy from there is nothing to filter on
    let gender = s
        .gender
        .and_then(|g| g.resolve(source.and_then(|f| f.gender)));
    let race = s.race.and_then(|r| r.resolve(source.and_then(|f| f.race)));
    if let Some(gender) = gender {
        faces.retain(|f| f.gender == Some(gender));
    }
    if let Some(race) = race {
        faces.retain(|f| f.race == Some(race));
    }
    if s.age_start.is_some() || s.age_end.is_some() {
        let (start, end) = (s.age_start.unwrap_or(0), s.age_end.unwrap_or(100));
        faces.retain(|f| f.age.is_some_and(|(a, b)| a < end && b > start));
    }
    faces
}

/// The faces `s` considers, in its order: the numbers faces go by (`reference_face_position` indexes this list).
pub fn sort_and_filter(
    mut faces: Vec<Face>,
    source: Option<&Face>,
    s: &FaceSelectorSettings,
) -> Vec<Face> {
    if faces.is_empty() {
        return faces;
    }
    sort_faces(&mut faces, s.order);
    filter_faces(faces, source, s)
}

/// `face_selector.select_faces` for a single still image (reference frame == target frame).
/// `reference` are faces from the reference frame (video); `None` means the target frame is its own reference.
pub fn select_faces(
    target_faces: Vec<Face>,
    reference: Option<&[Face]>,
    source: Option<&Face>,
    s: &FaceSelectorSettings,
) -> Vec<Face> {
    match s.mode {
        FaceSelectorMode::Picked => vec![],
        FaceSelectorMode::Many => sort_and_filter(target_faces, source, s),
        FaceSelectorMode::One => sort_and_filter(target_faces, source, s)
            .into_iter()
            .take(1)
            .collect(),
        FaceSelectorMode::Reference => {
            // the reference face comes from the filtered/sorted list, but matches are taken from all faces
            let reference_faces = sort_and_filter(
                reference.map_or_else(|| target_faces.clone(), <[Face]>::to_vec),
                source,
                s,
            );
            let position = s
                .reference_position
                .min(reference_faces.len().saturating_sub(1));
            let Some(reference) = reference_faces.get(position).cloned() else {
                return vec![];
            };
            target_faces
                .into_iter()
                .filter(|f| face_distance(f, &reference) < s.reference_distance.get())
                .collect()
        }
    }
}

/* ---------------- face tracker ---------------- */

fn average_points<const N: usize>(previous: &[P2; N], next: &[P2; N], factor: f64) -> [P2; N] {
    std::array::from_fn(|i| {
        let (a, b) = (previous[i], next[i]);
        [
            a[0] * (1.0 - factor) + b[0] * factor,
            a[1] * (1.0 - factor) + b[1] * factor,
        ]
    })
}

/// `average_face_geometry`: a face between two detections of the same person. Geometry is interpolated; identity,
/// scores and classification come from whichever detection is closer.
fn average_face_geometry(first: &Face, next: &Face, factor: f64) -> Face {
    let anchor = if factor < 0.5 { first } else { next };
    Face {
        bbox: first.bbox.lerp(next.bbox, factor),
        lm5: average_points(&first.lm5, &next.lm5, factor),
        lm5_68: average_points(&first.lm5_68, &next.lm5_68, factor),
        lm68: average_points(&first.lm68, &next.lm68, factor),
        ..anchor.clone()
    }
}

/// `refill_faces`: gaps between detections of one track are filled by interpolating between the two surrounding faces.
fn refill_faces(faces: &[Option<Face>]) -> Vec<Face> {
    let mut filled = Vec::new();
    let mut previous: Option<(usize, &Face)> = None;
    for (index, face) in faces.iter().enumerate() {
        let Some(face) = face else { continue };
        if let Some((anchor, before)) = previous {
            for gap in anchor + 1..index {
                let factor = (gap - anchor) as f64 / (index - anchor) as f64;
                filled.push(average_face_geometry(before, face, factor));
            }
        }
        filled.push(face.clone());
        previous = Some((index, face));
    }
    filled
}

/// `track_faces`: link the faces of consecutive frames into tracks by bounding-box overlap (above `score`), and return,
/// for every track that spans the middle frame, its face there. When the detector missed a face in the middle frame
/// but found it before and after, that face is interpolated.
/// `frames` holds the detections of each frame of the window (empty for frames that do not exist).
pub fn track_faces(frames: &[&[Face]], score: f32) -> Vec<Face> {
    let target = frames.len() / 2;
    let mut tracks: Vec<std::collections::BTreeMap<usize, &Face>> = Vec::new();
    for (index, faces) in frames.iter().enumerate() {
        for face in *faces {
            let mut best: Option<usize> = None;
            let mut best_score = f64::from(score);
            for (t, track) in tracks.iter().enumerate() {
                let Some((_, last)) = track.last_key_value() else {
                    continue;
                };
                let overlap = face.bbox.overlap(&last.bbox);
                if overlap > best_score {
                    best_score = overlap;
                    best = Some(t);
                }
            }
            match best {
                Some(t) => {
                    tracks[t].insert(index, face);
                }
                None => tracks.push(std::collections::BTreeMap::from([(index, face)])),
            }
        }
    }
    let mut result = Vec::new();
    for track in &tracks {
        let (Some((&first, _)), Some((&last, _))) =
            (track.first_key_value(), track.last_key_value())
        else {
            continue;
        };
        if (first..=last).contains(&target) {
            let span: Vec<Option<Face>> = (first..=last)
                .map(|i| track.get(&i).map(|f| (*f).clone()))
                .collect();
            result.push(refill_faces(&span).swap_remove(target - first));
        }
    }
    result
}

pub fn average_identity(faces: &[Face]) -> Option<Face> {
    let first = faces.first()?.clone();
    let mean = |pick: fn(&Face) -> &[f32]| -> Arc<[f32]> {
        let mut acc = vec![0.0f32; pick(&first).len()];
        for f in faces {
            acc.iter_mut().zip(pick(f)).for_each(|(a, v)| *a += v);
        }
        acc.iter().map(|v| v / faces.len() as f32).collect()
    };
    Some(Face {
        embedding: mean(|f| &f.embedding),
        embedding_norm: mean(|f| &f.embedding_norm),
        ..first
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::settings::Settings;

    fn face_at(x: f64, y: f64) -> Face {
        let bbox = BBox::new(x, y, x + 100.0, y + 100.0);
        let points = |dx: f64| [[x + dx, y + dx]; 5];
        Face {
            bbox,
            detector_score: 0.9,
            lm5: points(10.0),
            lm5_68: points(10.0),
            lm68: [[x, y]; 68],
            embedding: [x as f32].into(),
            embedding_norm: [x as f32].into(),
            gender: None,
            age: None,
            race: None,
        }
    }

    #[test]
    fn boxes_are_ordered_moved_scaled_and_blended_edge_by_edge() {
        let b = BBox::new(10.0, 40.0, 0.0, 20.0).ordered();
        assert_eq!(b, BBox::new(0.0, 20.0, 10.0, 40.0));
        assert_eq!((b.width(), b.height(), b.area()), (10.0, 20.0, 200.0));
        assert_eq!(b.centre(), [5.0, 30.0]);
        assert_eq!(b.shifted(1.0, -2.0), BBox::new(1.0, 18.0, 11.0, 38.0));
        assert_eq!(b.scaled(2.0, 0.5), BBox::new(0.0, 10.0, 20.0, 20.0));
        assert_eq!(
            b.lerp(BBox::new(10.0, 40.0, 20.0, 60.0), 0.5),
            BBox::new(5.0, 30.0, 15.0, 50.0)
        );
        assert_eq!(
            BBox::enclosing([[3.0, 9.0], [-1.0, 4.0], [2.0, 12.0]]),
            BBox::new(-1.0, 4.0, 3.0, 12.0)
        );
    }

    #[test]
    fn a_landmarker_that_returns_the_wrong_count_is_an_error() {
        assert!(fixed::<68>(vec![[0.0; 2]; 68], "m").is_ok());
        let error = fixed::<68>(vec![[0.0; 2]; 5], "peppa_wutz").unwrap_err();
        assert_eq!(
            error.to_string(),
            "peppa_wutz returned 5 landmarks, expected 68"
        );
    }

    #[test]
    fn overlap_is_intersection_over_union() {
        assert_eq!(
            BBox::new(0.0, 0.0, 10.0, 10.0).overlap(&BBox::new(0.0, 0.0, 10.0, 10.0)),
            1.0
        );
        assert_eq!(
            BBox::new(0.0, 0.0, 10.0, 10.0).overlap(&BBox::new(20.0, 20.0, 30.0, 30.0)),
            0.0
        );
        assert!(
            (BBox::new(0.0, 0.0, 10.0, 10.0).overlap(&BBox::new(5.0, 0.0, 15.0, 10.0)) - 1.0 / 3.0)
                .abs()
                < 1e-12
        );
        assert_eq!(
            BBox::new(0.0, 0.0, 0.0, 0.0).overlap(&BBox::new(0.0, 0.0, 0.0, 0.0)),
            0.0
        );
    }

    #[test]
    fn a_missed_middle_detection_is_interpolated() {
        // five frames, the face drifts right by 10 px per frame, but the detector missed it in the middle frame
        let faces: Vec<Vec<Face>> = (0..5)
            .map(|i| {
                if i == 2 {
                    vec![]
                } else {
                    vec![face_at(f64::from(i) * 10.0, 0.0)]
                }
            })
            .collect();
        let window: Vec<&[Face]> = faces.iter().map(std::vec::Vec::as_slice).collect();
        let tracked = track_faces(&window, 0.1);
        assert_eq!(tracked.len(), 1);
        assert_eq!(tracked[0].bbox, BBox::new(20.0, 0.0, 120.0, 100.0));
        assert_eq!(tracked[0].lm5[0], [30.0, 10.0]);
        // halfway between frames 1 and 3: the identity comes from the next detection (factor 0.5 is not < 0.5)
        assert_eq!(*tracked[0].embedding, [30.0]);
    }

    #[test]
    fn tracks_must_span_the_middle_frame() {
        // five frames (middle = 2). Person A is seen in frames 0-1 only: that track ends before the middle, so A is not
        // returned. Person B is seen in frames 1 and 3 but missed in 2: the track spans the middle, so B is interpolated.
        let a = |i: usize| face_at(i as f64, 0.0);
        let b = |i: usize| face_at(500.0 + i as f64 * 4.0, 0.0);
        let faces = [vec![a(0)], vec![a(1), b(1)], vec![], vec![b(3)], vec![]];
        let window: Vec<&[Face]> = faces.iter().map(std::vec::Vec::as_slice).collect();
        let tracked = track_faces(&window, 0.1);
        assert_eq!(tracked.len(), 1);
        assert_eq!(tracked[0].bbox.x1, 508.0); // halfway between 504 and 512
    }

    #[test]
    fn two_people_keep_separate_tracks() {
        let faces: Vec<Vec<Face>> = (0..3)
            .map(|i| {
                vec![
                    face_at(f64::from(i), 0.0),
                    face_at(500.0 + f64::from(i), 0.0),
                ]
            })
            .collect();
        let window: Vec<&[Face]> = faces.iter().map(std::vec::Vec::as_slice).collect();
        let tracked = track_faces(&window, 0.1);
        let mut xs: Vec<f64> = tracked.iter().map(|f| f.bbox.x1).collect();
        xs.sort_by(f64::total_cmp);
        assert_eq!(xs, [1.0, 501.0]);
    }

    #[test]
    fn overlap_must_exceed_the_score() {
        // 50 px shift of a 100 px box → IoU 1/3: linked at score 0.3, separate at 0.4 (then neither spans the middle... )
        let faces = [
            vec![face_at(0.0, 0.0)],
            vec![face_at(50.0, 0.0)],
            vec![face_at(100.0, 0.0)],
        ];
        let window: Vec<&[Face]> = faces.iter().map(std::vec::Vec::as_slice).collect();
        assert_eq!(track_faces(&window, 0.3).len(), 1);
        assert_eq!(track_faces(&window, 0.4).len(), 1); // the middle face still starts its own track
        let sparse = [vec![face_at(0.0, 0.0)], vec![], vec![face_at(50.0, 0.0)]];
        let window: Vec<&[Face]> = sparse.iter().map(std::vec::Vec::as_slice).collect();
        assert_eq!(
            track_faces(&window, 0.3).len(),
            1,
            "linked across the gap and interpolated"
        );
        assert_eq!(
            track_faces(&window, 0.4).len(),
            0,
            "not linked, so nothing spans the missing middle frame"
        );
    }

    #[test]
    fn nms_threshold_depends_on_models_and_angles() {
        assert_eq!(nms_threshold(Ensemble::MANY, 1), 0.1);
        assert_eq!(nms_threshold(Ensemble::MANY, 4), 0.1);
        assert_eq!(
            [1, 2, 3, 4].map(|n| nms_threshold(Ensemble::Only(DetectorModel::YoloFace), n)),
            [0.4, 0.3, 0.2, 0.1]
        );
    }

    #[test]
    fn margins_are_a_share_of_each_side() {
        let frame = Img::new(200, 100);
        let mut s = Settings::default();
        assert_eq!(margins(&frame, &s.detector), [0; 4]);
        // 100 -> 50 % of that side; 40 -> 20 %; values above 100 are clamped
        s.detector.margin = [100, 40, 250, 0].into();
        assert_eq!(margins(&frame, &s.detector), [50, 40, 50, 0]);
    }

    /// Prints how many faces are found in an image rotated by 0 / 90 / 180 / 270 degrees with the angles setting
    /// `[0]` and `[0, 90, 180, 270]`. Needs the detector, landmarker and recognizer models in `.assets/models`:
    /// `FF_IMAGE=<photo> FF_DETECTOR=scrfd cargo test count_faces_by_angle -- --ignored --nocapture`
    #[test]
    #[ignore = "prints counts for a picture given in FF_IMAGE; needs the face models in .assets/models"]
    fn count_faces_by_angle() {
        let path =
            std::env::var("FF_IMAGE").unwrap_or_else(|_| ".assets/examples/source.jpg".into());
        let registry = crate::registry::Registry::load(
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(".assets/models"),
        )
        .unwrap();
        let engine = Engine::new(std::env::temp_dir().join("ff-test-cache"), false).unwrap();
        let mut s = Settings {
            processors: vec![crate::options::Processor::FaceSwapper],
            ..Settings::default()
        };
        if let Ok(model) = std::env::var("FF_DETECTOR") {
            s.detector.model = Ensemble::Only(model.parse().unwrap());
            s.detector.size = Size::square(640);
        }
        if let Ok(margin) = std::env::var("FF_MARGIN") {
            let mut sides = [0u32; 4];
            for (slot, value) in sides.iter_mut().zip(margin.split(',')) {
                *slot = value.parse().unwrap();
            }
            s.detector.margin = sides.into();
        }
        if let Some(score) = std::env::var("FF_SCORE")
            .ok()
            .and_then(|v| v.parse::<f32>().ok())
            .and_then(|v| crate::ranged::Unit::try_from(v).ok())
        {
            s.detector.score = score;
        }
        for id in s.face_core_units() {
            engine
                .load_unit(
                    registry.unit(&id).unwrap(),
                    &std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(".assets/models"),
                    1,
                )
                .unwrap();
        }
        let img = Img::load(std::path::Path::new(&path)).unwrap();
        for angle in Angle::ALL {
            let (m, size) = rotation_and_size(angle, Size::new(img.w, img.h));
            let rotated = img.warp_affine(&m, size.w, size.h, Border::Constant);
            let mut counts = Vec::new();
            for angles in [vec![Angle::Deg0], Angle::ALL.to_vec()] {
                s.detector.angles = angles.into_iter().collect();
                let found = detect_faces(&engine, &rotated, &s.detector, false).unwrap();
                // the box centre in the rotated frame tells whether the face was found where it really is
                counts.push((
                    found.len(),
                    found
                        .first()
                        .map(|f| (f.bbox.centre()[0].round(), f.bbox.centre()[1].round())),
                ));
            }
            println!(
                "ROT {:>3}°  angles [0]: {:?}   angles [0,90,180,270]: {:?}",
                angle.degrees(),
                counts[0],
                counts[1]
            );
        }
    }
}
