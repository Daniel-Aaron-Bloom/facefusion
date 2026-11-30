//! Content analyser: three NSFW classifiers vote, two of three blocks the target.
//!
//! * images are analysed once before processing;
//! * videos are sampled one frame per second of video (`frame_number % int(fps) == 0`, inside the trim range) and
//!   blocked when more than 10 % of the sampled frames are flagged;
//! * the webcam checks every `int(fps)`-th frame and ends the session when one is flagged.
//!
//! The models run on the CPU on macOS (CoreML gives wrong scores for them; see `engine.rs`).

use crate::options::FileKey;
use crate::{
    control::Control,
    engine::Engine,
    imgops::Img,
    infer::{self, Input},
    options::{Module, Size},
    unit_id::UnitId,
    video,
    workspace::Workspace,
};
use anyhow::Result;
use std::path::Path;

/// One of the three classifiers: its registry name, input size and input normalisation.
struct Spec {
    name: &'static str,
    size: Size,
    mean: [f32; 3],
    std: [f32; 3],
}

// the CLIP constants of nsfw_3 are kept as published, digit for digit
#[allow(clippy::excessive_precision)]
const MODELS: [Spec; 3] = [
    Spec {
        name: "nsfw_1",
        size: Size::square(640),
        mean: [0.0; 3],
        std: [1.0; 3],
    },
    Spec {
        name: "nsfw_2",
        size: Size::square(384),
        mean: [0.5; 3],
        std: [0.5; 3],
    },
    Spec {
        name: "nsfw_3",
        size: Size::square(448),
        mean: [0.48145466, 0.4578275, 0.40821073],
        std: [0.26862954, 0.26130258, 0.27577711],
    },
];

/// Videos with more flagged samples than this share (percent) are blocked.
const VIDEO_THRESHOLD: f64 = 10.0;

/// Every run that processes a target needs these models.
pub fn units() -> Vec<UnitId> {
    MODELS
        .iter()
        .map(|m| UnitId::new(Module::ContentAnalyser, m.name))
        .collect()
}

/// `fit_contain_frame` + normalisation: the frame is scaled to fit the model size, centred on black, then
/// `(rgb / 255 - mean) / std` as NCHW.
fn prepare(img: &Img, size: Size, mean: [f32; 3], std: [f32; 3]) -> Vec<f32> {
    let scale = (size.h as f64 / img.h as f64).min(size.w as f64 / img.w as f64);
    let (nw, nh) = (
        ((img.w as f64 * scale) as usize).clamp(1, size.w),
        ((img.h as f64 * scale) as usize).clamp(1, size.h),
    );
    let (sx, sy) = ((size.w - nw) / 2, (size.h - nh) / 2);
    let small = resize_bilinear(img, nw, nh);
    let mut canvas = Img::new(size.w, size.h);
    canvas.paste(&small, sx, sy);
    canvas.to_nchw(255.0, mean, std)
}

/// `cv2.resize(..., INTER_LINEAR)`: plain two-tap bilinear, with no anti-aliasing when shrinking (unlike `Img::resize`).
fn resize_bilinear(img: &Img, w: usize, h: usize) -> Img {
    let mut out = Img::new(w, h);
    let (kx, ky) = (img.w as f64 / w as f64, img.h as f64 / h as f64);
    for (y, row) in out.rows_mut().enumerate() {
        let fy = ((y as f64 + 0.5) * ky - 0.5).max(0.0);
        let y0 = (fy.floor() as usize).min(img.h - 1);
        let y1 = (y0 + 1).min(img.h - 1);
        let wy = (fy - y0 as f64) as f32;
        for (x, pixel) in row.iter_mut().enumerate() {
            let fx = ((x as f64 + 0.5) * kx - 0.5).max(0.0);
            let x0 = (fx.floor() as usize).min(img.w - 1);
            let x1 = (x0 + 1).min(img.w - 1);
            let wx = (fx - x0 as f64) as f32;
            for (c, value) in pixel.iter_mut().enumerate() {
                let p = |xx: usize, yy: usize| img.row(yy)[xx][c];
                let top = p(x0, y0) * (1.0 - wx) + p(x1, y0) * wx;
                let bottom = p(x0, y1) * (1.0 - wx) + p(x1, y1) * wx;
                // OpenCV resizes 8-bit images into 8-bit images
                *value = (top * (1.0 - wy) + bottom * wy).round();
            }
        }
    }
    out
}

/// A model is flagged when its score exceeds the threshold (`> 0.2`, `> 0.25`, `> 10.5`).
const THRESHOLDS: [f64; 3] = [0.2, 0.25, 10.5];

/// nsfw_1 is a detector, output `(1, 4 + classes, anchors)`: the best class score of any anchor.
fn score_1(shape: &[i64], data: &[f32]) -> f64 {
    let (channels, anchors) = (shape[1] as usize, shape[2] as usize);
    f64::from(
        data[4 * anchors..channels * anchors]
            .iter()
            .copied()
            .fold(f32::MIN, f32::max),
    )
}

/// nsfw_2 is a two-logit classifier.
fn score_2(data: &[f32]) -> f64 {
    f64::from(data[0] - data[1])
}

/// nsfw_3 is a four-logit classifier; the last two classes are the unsafe ones.
fn score_3(data: &[f32]) -> f64 {
    f64::from((data[2] + data[3]) - (data[0] + data[1]))
}

pub fn score(engine: &Engine, model: usize, img: &Img) -> Result<f64> {
    let Spec {
        name,
        size,
        mean,
        std,
    } = MODELS[model];
    let input = Input::new(
        "input",
        vec![1, 3, size.h as i64, size.w as i64],
        prepare(img, size, mean, std),
    );
    let out = infer::run(
        engine,
        &UnitId::new(Module::ContentAnalyser, name),
        FileKey::ContentAnalyser,
        vec![input],
    )?;
    let out = out
        .first()
        .ok_or_else(|| anyhow::anyhow!("{name} returned nothing"))?;
    Ok(match model {
        0 => score_1(&out.shape, &out.data),
        1 => score_2(&out.data),
        _ => score_3(&out.data),
    })
}

fn flagged(engine: &Engine, model: usize, img: &Img) -> Result<bool> {
    Ok(score(engine, model, img)? > THRESHOLDS[model])
}

/// `detect_nsfw`: at least two of the three models agree. The third only runs when the first two disagree,
/// which gives the same answer as evaluating all three.
pub fn detect_nsfw(engine: &Engine, img: &Img) -> Result<bool> {
    let first = flagged(engine, 0, img)?;
    let second = flagged(engine, 1, img)?;
    if first == second {
        return Ok(first);
    }
    flagged(engine, 2, img)
}

/* ---------------- verdicts are remembered per file (`Workspace::verdicts`), so a re-run does not analyse a target twice ---------------- */

pub fn analyse_image(ws: &Workspace, path: &Path) -> Result<bool> {
    ws.verdicts
        .get_or_try_insert_with((path.to_path_buf(), None), || {
            detect_nsfw(&ws.engine, &Img::load(path)?)
        })
}

/// `analyse_video`: one sample per second of video inside `trim`; blocked above 10 % flagged.
pub fn analyse_video(
    ws: &Workspace,
    path: &Path,
    meta: &video::VideoMeta,
    trim: (u64, u64),
    control: Control,
) -> Result<bool> {
    let step = (meta.fps as u64).max(1);
    ws.verdicts
        .get_or_try_insert_with((path.to_path_buf(), Some(trim)), || {
            let expected = if trim.1 > trim.0.div_ceil(step) * step {
                (trim.1 - 1 - trim.0.div_ceil(step) * step) / step + 1
            } else {
                0
            };
            let (mut total, mut flagged) = (0u64, 0u64);
            video::for_each_sampled_frame(path, meta, trim, step, control.token(), |_, frame| {
                total += 1;
                if detect_nsfw(&ws.engine, &frame)? {
                    flagged += 1;
                }
                control.progress(total as f32 / expected.max(1) as f32, "");
                // the verdict cannot fall back below the threshold once the flagged share of *all* samples is above it
                Ok(flagged as f64 / expected as f64 * 100.0 > VIDEO_THRESHOLD)
            })?;
            control.check()?;
            Ok(total > 0 && flagged as f64 / total as f64 * 100.0 > VIDEO_THRESHOLD)
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn units_are_the_three_models() {
        assert_eq!(
            units().iter().map(ToString::to_string).collect::<Vec<_>>(),
            [
                "content_analyser:nsfw_1",
                "content_analyser:nsfw_2",
                "content_analyser:nsfw_3"
            ]
        );
    }

    #[test]
    fn scores_follow_the_formulas() {
        // (1, 9, 3): 4 box channels then 5 classes over 3 anchors
        let mut det = vec![0.9f32; 9 * 3];
        det[..4 * 3].fill(5.0); // box coordinates are ignored
        det[4 * 3..].fill(0.19);
        assert_eq!(score_1(&[1, 9, 3], &det), f64::from(0.19f32));
        det[8 * 3 + 2] = 0.21;
        assert_eq!(score_1(&[1, 9, 3], &det), f64::from(0.21f32));
        assert!(score_1(&[1, 9, 3], &det) > THRESHOLDS[0]);

        assert!(score_2(&[0.3, 0.0]) > THRESHOLDS[1] && score_2(&[0.2, 0.0]) <= THRESHOLDS[1]);
        assert!(
            score_3(&[0.0, 0.0, 5.3, 5.3]) > THRESHOLDS[2]
                && score_3(&[0.0, 0.0, 5.2, 5.2]) <= THRESHOLDS[2]
        );
    }

    #[test]
    fn frames_are_fitted_onto_black() {
        // a 4x2 white frame into a 8x8 model: scale 2 → 8x4, centred vertically (2 rows of padding each side)
        let mut img = Img::new(4, 2);
        img.data.fill(255.0);
        let data = prepare(&img, Size::square(8), [0.0; 3], [1.0; 3]);
        let plane = 64;
        let px = |x: usize, y: usize| data[y * 8 + x];
        assert_eq!(data.len(), plane * 3);
        assert_eq!(
            (px(0, 1), px(0, 2), px(7, 5), px(0, 6)),
            (0.0, 1.0, 1.0, 0.0)
        );
    }

    #[test]
    fn bilinear_matches_opencv_pixel_centres() {
        // 4 → 2 pixels: dst(0) samples src(0.5) = avg(0,1), dst(1) samples src(2.5) = avg(2,3)
        let mut img = Img::new(4, 1);
        for x in 0..4 {
            img.data[x * 3..x * 3 + 3].fill([0.0, 10.0, 20.0, 30.0][x]);
        }
        let out = resize_bilinear(&img, 2, 1);
        assert_eq!((out.data[0], out.data[3]), (5.0, 25.0));
        // and rounds to the nearest integer
        let mut odd = Img::new(2, 1);
        odd.data[3..].fill(1.0);
        assert_eq!(resize_bilinear(&odd, 4, 1).data[3], 0.0); // 0.25 → 0
    }

    /// Prints the three raw scores; compare with the reference script `tools/content_scores.py`. Needs the nsfw models in `.assets/models`.
    #[test]
    #[ignore = "prints scores for comparison with the Python analyser; needs the nsfw models in .assets/models"]
    fn print_scores() {
        let path =
            std::env::var("FF_IMAGE").unwrap_or_else(|_| ".assets/examples/source.jpg".into());
        let registry = crate::registry::Registry::load(
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(".assets/models"),
        )
        .unwrap();
        let engine = Engine::new(std::env::temp_dir().join("ff-test-cache"), false).unwrap();
        for id in units() {
            let unit = registry.unit(&id).unwrap();
            engine
                .load_unit(
                    unit,
                    &Path::new(env!("CARGO_MANIFEST_DIR")).join(".assets/models"),
                    1,
                )
                .unwrap();
        }
        let img = Img::load(Path::new(&path)).unwrap();
        for model in 0..3 {
            println!(
                "SCORE nsfw_{} {:.6}",
                model + 1,
                score(&engine, model, &img).unwrap()
            );
        }
    }
}
