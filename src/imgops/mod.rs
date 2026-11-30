//! Minimal image/affine toolkit matching the OpenCV semantics the models were trained with.
//! Images are interleaved f32, RGB order, 0..255 for colour and 0..1 for single-channel masks.

mod affine;
mod color;
mod filter;
mod resample;

pub use affine::{Affine, P2};
pub use color::{
    histogram_difference, lab_to_rgb, lab8_to_rgb, match_frame_color, optimize_contrast,
    rgb_to_lab, rgb_to_lab8,
};

use anyhow::{Context, Result};
use std::path::Path;

/// `w × h` pixels of `C` interleaved f32 channels. The channel count is part of the type, so a mask cannot be
/// handed to something that wants colour: use [`Img`] and [`Mask`].
#[derive(Clone, Debug)]
pub struct Image<const C: usize> {
    pub w: usize,
    pub h: usize,
    pub data: Vec<f32>,
}

/// RGB, 0..255.
pub type Img = Image<3>;

/// One channel, 0..1: how much of each pixel to keep.
pub type Mask = Image<1>;

/// `cv2.addWeighted(a, 1 - w, b, w, 0)` for same-sized images.
pub fn blend<const C: usize>(a: &Image<C>, b: &Image<C>, w: f32) -> Image<C> {
    let mut out = a.clone();
    out.data
        .iter_mut()
        .zip(&b.data)
        .for_each(|(x, y)| *x = (*x * (1.0 - w) + *y * w).clamp(0.0, 255.0));
    out
}

#[derive(Clone, Copy, PartialEq)]
pub enum Border {
    Replicate,
    Constant,
}

impl<const C: usize> Image<C> {
    pub fn new(w: usize, h: usize) -> Self {
        Self {
            w,
            h,
            data: vec![0.0; w * h * C],
        }
    }

    /// An image from interleaved samples; there must be exactly `w × h × C` of them.
    pub fn from_vec(w: usize, h: usize, data: Vec<f32>) -> Result<Self> {
        anyhow::ensure!(
            data.len() == w * h * C,
            "a {w}x{h} image of {C} channels holds {} samples, not {}",
            w * h * C,
            data.len()
        );
        Ok(Self { w, h, data })
    }

    /// Every pixel, row by row.
    pub fn pixels(&self) -> &[[f32; C]] {
        self.data.as_chunks::<C>().0
    }

    pub fn pixels_mut(&mut self) -> &mut [[f32; C]] {
        self.data.as_chunks_mut::<C>().0
    }

    /// The pixels of row `y`.
    pub fn row(&self, y: usize) -> &[[f32; C]] {
        &self.pixels()[y * self.w..(y + 1) * self.w]
    }

    /// The rows, top to bottom.
    pub fn rows(&self) -> impl ExactSizeIterator<Item = &[[f32; C]]> {
        self.pixels().chunks_exact(self.w.max(1))
    }

    /// The rows, top to bottom, to write into.
    pub fn rows_mut(&mut self) -> impl ExactSizeIterator<Item = &mut [[f32; C]]> {
        let w = self.w.max(1);
        self.pixels_mut().chunks_exact_mut(w)
    }

    /// Copy `src` into this image, its top-left corner at `(x, y)`; it must fit.
    pub fn paste(&mut self, src: &Self, x: usize, y: usize) {
        assert!(
            x + src.w <= self.w && y + src.h <= self.h,
            "a {}x{} image does not fit at ({x}, {y}) in {}x{}",
            src.w,
            src.h,
            self.w,
            self.h
        );
        for (sy, line) in src.rows().enumerate() {
            let start = (y + sy) * self.w + x;
            self.pixels_mut()[start..start + src.w].copy_from_slice(line);
        }
    }

    /// The `w × h` part of the image whose top-left corner is `(x, y)`; it must lie inside.
    pub fn crop(&self, x: usize, y: usize, w: usize, h: usize) -> Self {
        assert!(
            x + w <= self.w && y + h <= self.h,
            "a {w}x{h} crop at ({x}, {y}) is outside {}x{}",
            self.w,
            self.h
        );
        let mut out = Self::new(w, h);
        for (cy, line) in out.rows_mut().enumerate() {
            line.copy_from_slice(&self.row(y + cy)[x..x + w]);
        }
        out
    }

    /// An image from planar (CHW) model output; `convert(value, channel)` turns each sample into a pixel value.
    pub fn from_planar(
        data: &[f32],
        w: usize,
        h: usize,
        convert: impl Fn(f32, usize) -> f32,
    ) -> Self {
        let plane = w * h;
        let mut img = Self::new(w, h);
        for (i, pixel) in img.data.as_chunks_mut::<C>().0.iter_mut().enumerate() {
            for (channel, value) in pixel.iter_mut().enumerate() {
                *value = convert(data[channel * plane + i], channel);
            }
        }
        img
    }

    #[inline]
    fn px(&self, x: i64, y: i64, ch: usize, border: Border) -> f32 {
        let (xi, yi) = match border {
            Border::Replicate => (x.clamp(0, self.w as i64 - 1), y.clamp(0, self.h as i64 - 1)),
            Border::Constant => {
                if x < 0 || y < 0 || x >= self.w as i64 || y >= self.h as i64 {
                    return 0.0;
                }
                (x, y)
            }
        };
        self.data[(yi as usize * self.w + xi as usize) * C + ch]
    }

    /// Bilinear sample at a floating point position.
    fn sample(&self, x: f64, y: f64, ch: usize, border: Border) -> f32 {
        let (x0, y0) = (x.floor(), y.floor());
        let (fx, fy) = ((x - x0) as f32, (y - y0) as f32);
        let (x0, y0) = (x0 as i64, y0 as i64);
        let top = self.px(x0, y0, ch, border) * (1.0 - fx) + self.px(x0 + 1, y0, ch, border) * fx;
        let bottom =
            self.px(x0, y0 + 1, ch, border) * (1.0 - fx) + self.px(x0 + 1, y0 + 1, ch, border) * fx;
        top * (1.0 - fy) + bottom * fy
    }
}

impl Img {
    pub fn load(path: &Path) -> Result<Self> {
        let rgb = image::open(path)
            .with_context(|| format!("cannot read {}", path.display()))?
            .to_rgb8();
        let (w, h) = (rgb.width() as usize, rgb.height() as usize);
        Self::from_vec(w, h, rgb.into_raw().into_iter().map(f32::from).collect())
    }

    pub fn to_rgb8(&self) -> image::RgbImage {
        let mut out = image::RgbImage::new(self.w as u32, self.h as u32);
        for (dst, px) in out.pixels_mut().zip(self.pixels()) {
            *dst = image::Rgb(px.map(|v| v.round().clamp(0.0, 255.0) as u8));
        }
        out
    }

    /// Swap R and B (RGB <-> BGR) for models that were trained on OpenCV-ordered input.
    pub fn flip_channels(&self) -> Img {
        let mut out = self.clone();
        for px in out.data.as_chunks_mut::<3>().0.iter_mut() {
            px.swap(0, 2);
        }
        out
    }

    /// HWC → CHW with batch dim, applying `(v / scale - mean) / std` per channel.
    pub fn to_nchw(&self, scale: f32, mean: [f32; 3], std: [f32; 3]) -> Vec<f32> {
        let plane = self.w * self.h;
        let mut out = vec![0.0; plane * 3];
        for (i, pixel) in self.pixels().iter().enumerate() {
            for (ch, value) in pixel.iter().enumerate() {
                out[ch * plane + i] = (value / scale - mean[ch]) / std[ch];
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn paste_and_crop_are_inverses() {
        let mut canvas = Img::new(5, 4);
        let mut patch = Img::new(2, 3);
        patch
            .data
            .iter_mut()
            .enumerate()
            .for_each(|(i, v)| *v = i as f32 + 1.0);
        canvas.paste(&patch, 2, 1);
        assert_eq!(canvas.crop(2, 1, 2, 3).data, patch.data);
        assert_eq!(
            canvas.pixels()[0],
            [0.0; 3],
            "outside the patch nothing changed"
        );
        assert_eq!(canvas.pixels()[5 + 2], [1.0, 2.0, 3.0]);
        assert_eq!(canvas.crop(0, 0, 5, 4).data, canvas.data);
    }

    #[test]
    fn rows_come_top_to_bottom_and_can_be_written() {
        let mut img = Mask::new(3, 2);
        for (y, row) in img.rows_mut().enumerate() {
            for (x, [v]) in row.iter_mut().enumerate() {
                *v = (10 * y + x) as f32;
            }
        }
        assert_eq!(img.data, [0.0, 1.0, 2.0, 10.0, 11.0, 12.0]);
        assert_eq!(img.rows().len(), 2);
        assert_eq!(img.row(1), [[10.0], [11.0], [12.0]]);
        assert_eq!(
            Mask::new(0, 0).rows().count(),
            0,
            "an empty image has no rows (and no division by zero)"
        );
    }

    #[test]
    fn an_image_needs_exactly_its_samples() {
        assert!(Img::from_vec(2, 1, vec![0.0; 6]).is_ok());
        assert!(Img::from_vec(2, 1, vec![0.0; 5]).is_err());
    }

    #[test]
    fn planar_output_becomes_interleaved_pixels() {
        // two channels of a 2x1 image: R plane [1, 2], G plane [10, 20]
        let img = Image::<2>::from_planar(&[1.0, 2.0, 10.0, 20.0], 2, 1, |v, channel| {
            if channel == 1 { v + 0.5 } else { v }
        });
        assert_eq!((img.w, img.h), (2, 1));
        assert_eq!(img.data, [1.0, 10.5, 2.0, 20.5]);
    }

    /// An array read from a fixture, whatever its channel count.
    struct Raw {
        w: usize,
        h: usize,
        c: usize,
        data: Vec<f32>,
    }

    impl Raw {
        fn of<const C: usize>(img: Image<C>) -> Self {
            Self {
                w: img.w,
                h: img.h,
                c: C,
                data: img.data,
            }
        }

        fn image<const C: usize>(&self) -> Image<C> {
            assert_eq!(self.c, C);
            Image {
                w: self.w,
                h: self.h,
                data: self.data.clone(),
            }
        }
    }

    fn read_array(dir: &Path, v: &serde_json::Value) -> Raw {
        let bytes = std::fs::read(dir.join(v["file"].as_str().unwrap())).unwrap();
        let (w, h, c) = (
            v["w"].as_u64().unwrap() as usize,
            v["h"].as_u64().unwrap() as usize,
            v["c"].as_u64().unwrap() as usize,
        );
        let data: Vec<f32> = match v["dtype"].as_str().unwrap() {
            "uint8" => bytes.iter().map(|b| f32::from(*b)).collect(),
            "float32" => bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect(),
            other => panic!("dtype {other}"),
        };
        assert_eq!(data.len(), w * h * c);
        Raw { w, h, c, data }
    }

    /// One resampling case for images of `C` channels.
    fn resample<const C: usize>(case: &serde_json::Value, input: &Raw) -> Raw {
        let input = input.image::<C>();
        let size = |k: &str| -> (usize, usize) {
            let a = case[k].as_array().unwrap();
            (
                a[0].as_u64().unwrap() as usize,
                a[1].as_u64().unwrap() as usize,
            )
        };
        let (w, h) = size("size");
        Raw::of(match case["op"].as_str().unwrap() {
            "warp" => {
                let m: Vec<f64> = case["matrix"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|v| v.as_f64().unwrap())
                    .collect();
                let border = if case["border"] == "replicate" {
                    Border::Replicate
                } else {
                    Border::Constant
                };
                input.warp_affine(
                    &Affine::from_rows([m[0], m[1], m[2], m[3], m[4], m[5]]),
                    w,
                    h,
                    border,
                )
            }
            "resize_area" => input.resize_area(w, h),
            "resize_linear" => input.resize(w, h),
            "resize_cubic" => input.resize_cubic(w, h),
            other => panic!("op {other}"),
        })
    }

    /// Compares the resampling primitives against OpenCV. Generate the references with
    /// `python3 -I tools/make_resample_fixtures.py <dir>` and run
    /// `FF_RESAMPLE_DIR=<dir> cargo test --release resample_parity -- --ignored --nocapture`.
    #[test]
    #[ignore = "needs the fixtures made by tools/make_resample_fixtures.py, in FF_RESAMPLE_DIR"]
    fn resample_parity() {
        let dir =
            std::path::PathBuf::from(std::env::var("FF_RESAMPLE_DIR").expect("FF_RESAMPLE_DIR"));
        let cases: Vec<serde_json::Value> =
            serde_json::from_slice(&std::fs::read(dir.join("manifest.json")).unwrap()).unwrap();
        println!(
            "{:<22} {:>8} {:>8} {:>8} {:>8}   site",
            "case", "max", "mean", "PSNR", ">2"
        );
        for case in cases {
            let inputs: Vec<Raw> = case["inputs"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| read_array(&dir, v))
                .collect();
            let expected = read_array(&dir, &case["expected"]);
            let mut got = match (case["op"].as_str().unwrap(), expected.c) {
                ("match_frame_color", 3) => {
                    Raw::of(match_frame_color(&inputs[0].image(), &inputs[1].image()))
                }
                (_, 1) => resample::<1>(&case, &inputs[0]),
                (_, 3) => resample::<3>(&case, &inputs[0]),
                (op, c) => panic!("op {op} on {c} channels"),
            };
            if case["expected"]["dtype"] == "uint8" {
                got.data
                    .iter_mut()
                    .for_each(|v| *v = v.round().clamp(0.0, 255.0));
            }
            assert_eq!(
                (got.w, got.h, got.c),
                (expected.w, expected.h, expected.c),
                "{}",
                case["name"]
            );
            let peak = if case["expected"]["dtype"] == "uint8" {
                255.0f64
            } else {
                f64::from(expected.data.iter().fold(0f32, |a, b| a.max(b.abs())))
            };
            let (mut max, mut sum, mut sq, mut over) = (0f32, 0f64, 0f64, 0usize);
            for (a, b) in got.data.iter().zip(&expected.data) {
                let d = (a - b).abs();
                max = max.max(d);
                sum += f64::from(d);
                sq += f64::from(d).powi(2);
                over += usize::from(d > 2.0);
            }
            let n = got.data.len() as f64;
            let psnr = if sq == 0.0 {
                f64::INFINITY
            } else {
                10.0 * (peak * peak / (sq / n)).log10()
            };
            println!(
                "{:<22} {:>8.2} {:>8.3} {:>8.1} {:>7.2}%   {}",
                case["name"].as_str().unwrap(),
                max,
                sum / n,
                psnr,
                over as f64 / n * 100.0,
                case["site"].as_str().unwrap()
            );
        }
    }
}
