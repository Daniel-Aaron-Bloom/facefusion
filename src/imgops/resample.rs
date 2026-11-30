//! Warping and resizing, with the interpolation of the OpenCV functions the models were trained with.

use super::{Affine, Border, Image};

impl<const C: usize> Image<C> {
    /// Bicubic resize (OpenCV INTER_CUBIC, a = -0.75), border replicated.
    pub fn resize_cubic(&self, w: usize, h: usize) -> Self {
        let (sx, sy) = (self.w as f64 / w as f64, self.h as f64 / h as f64);
        let weights = |t: f32| {
            let a = -0.75f32;
            let k = |x: f32| {
                let x = x.abs();
                if x <= 1.0 {
                    ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0
                } else if x < 2.0 {
                    (((x - 5.0) * x + 8.0) * x - 4.0) * a
                } else {
                    0.0
                }
            };
            [k(1.0 + t), k(t), k(1.0 - t), k(2.0 - t)]
        };
        let mut out = Self::new(w, h);
        for (y, row) in out.rows_mut().enumerate() {
            let fy = (y as f64 + 0.5) * sy - 0.5;
            let (y0, ty) = (fy.floor() as i64, (fy - fy.floor()) as f32);
            let wy = weights(ty);
            for (x, pixel) in row.iter_mut().enumerate() {
                let fx = (x as f64 + 0.5) * sx - 0.5;
                let (x0, tx) = (fx.floor() as i64, (fx - fx.floor()) as f32);
                let wx = weights(tx);
                for (ch, value) in pixel.iter_mut().enumerate() {
                    let mut acc = 0.0;
                    for (j, wyv) in wy.iter().enumerate() {
                        for (i, wxv) in wx.iter().enumerate() {
                            acc += wyv
                                * wxv
                                * self.px(
                                    x0 - 1 + i as i64,
                                    y0 - 1 + j as i64,
                                    ch,
                                    Border::Replicate,
                                );
                        }
                    }
                    *value = acc;
                }
            }
        }
        out
    }
}

/// OpenCV's `computeResizeAreaTab`: per destination index the covered source pixels and their weights.
fn area_weights(src: usize, dst: usize) -> Vec<Vec<(usize, f32)>> {
    let scale = src as f64 / dst as f64;
    (0..dst)
        .map(|d| {
            if scale < 1.0 {
                // enlarging: overlap of the destination cell with each source pixel
                let (f1, f2) = (d as f64 * scale, d as f64 * scale + scale);
                return (f1.floor() as usize..(f2.ceil() as usize).min(src))
                    .map(|s| {
                        (
                            s,
                            ((f2.min(s as f64 + 1.0) - f1.max(s as f64)) / scale) as f32,
                        )
                    })
                    .filter(|(_, a)| *a > 0.0)
                    .collect();
            }
            let (f1, f2) = (d as f64 * scale, d as f64 * scale + scale);
            let cell = scale.min(src as f64 - f1);
            let s2 = (f2.floor() as usize).min(src - 1);
            let s1 = (f1.ceil() as usize).min(s2);
            let mut taps = Vec::new();
            if s1 as f64 - f1 > 1e-3 {
                taps.push((s1 - 1, ((s1 as f64 - f1) / cell) as f32));
            }
            taps.extend((s1..s2).map(|s| (s, (1.0 / cell) as f32)));
            if f2 - s2 as f64 > 1e-3 {
                taps.push((s2, ((f2 - s2 as f64).min(1.0).min(cell) / cell) as f32));
            }
            taps
        })
        .collect()
}

impl<const C: usize> Image<C> {
    /// `cv2.warpAffine` with bilinear interpolation. OpenCV does no anti-aliasing here (not even when the
    /// flags say `INTER_AREA`, which `warpAffine` treats as bilinear), so a strong reduction aliases like it does.
    pub fn warp_affine(&self, m: &Affine, out_w: usize, out_h: usize, border: Border) -> Self {
        let inv = m.inverse();
        let mut out = Self::new(out_w, out_h);
        for (y, row) in out.rows_mut().enumerate() {
            for (x, pixel) in row.iter_mut().enumerate() {
                let (sx, sy) = inv.apply(x as f64, y as f64);
                for (ch, value) in pixel.iter_mut().enumerate() {
                    *value = self.sample(sx, sy, ch, border);
                }
            }
        }
        out
    }

    /// `cv2.resize` with the default `INTER_LINEAR`: two-tap bilinear, which aliases when shrinking.
    pub fn resize(&self, w: usize, h: usize) -> Self {
        let (sx, sy) = (w as f64 / self.w as f64, h as f64 / self.h as f64);
        // cv2 aligns pixel centres: dst(x) samples src((x + 0.5) / s - 0.5)
        let m = Affine::from_rows([sx, 0.0, (sx - 1.0) * 0.5, 0.0, sy, (sy - 1.0) * 0.5]);
        self.warp_affine(&m, w, h, Border::Replicate)
    }

    /// `resize_area` for 8-bit frames: OpenCV rounds the result to integers.
    pub fn resize_area_u8(&self, w: usize, h: usize) -> Self {
        let mut out = self.resize_area(w, h);
        out.data.iter_mut().for_each(|v| *v = v.round());
        out
    }

    /// `cv2.resize(..., INTER_AREA)`: every destination pixel is the average of the source area it covers, with
    /// fractional weights at the edges (so enlarging is nearest-neighbour-like). Matches OpenCV when both axes
    /// shrink or both grow; an axis that grows by a non-integer factor while the other shrinks takes another
    /// path in OpenCV that is not reproduced (the app never asks for it).
    pub fn resize_area(&self, w: usize, h: usize) -> Self {
        let (wx, wy) = (area_weights(self.w, w), area_weights(self.h, h));
        // horizontal pass: self.h rows of w pixels
        let mut mid = Self::new(w, self.h);
        for (src, dst) in self.rows().zip(mid.rows_mut()) {
            for (pixel, taps) in dst.iter_mut().zip(&wx) {
                for (ch, value) in pixel.iter_mut().enumerate() {
                    *value = taps.iter().map(|(sx, a)| src[*sx][ch] * a).sum();
                }
            }
        }
        let mut out = Self::new(w, h);
        for (dst, taps) in out.rows_mut().zip(&wy) {
            for (x, pixel) in dst.iter_mut().enumerate() {
                for (ch, value) in pixel.iter_mut().enumerate() {
                    *value = taps.iter().map(|(sy, a)| mid.row(*sy)[x][ch] * a).sum();
                }
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::imgops::Mask;

    #[test]
    fn warp_identity_is_exact() {
        let mut img = Mask::new(4, 4);
        img.data
            .iter_mut()
            .enumerate()
            .for_each(|(i, v)| *v = i as f32);
        let out = img.warp_affine(
            &Affine::from_rows([1.0, 0.0, 0.0, 0.0, 1.0, 0.0]),
            4,
            4,
            Border::Replicate,
        );
        assert_eq!(out.data, img.data);
    }

    #[test]
    fn resize_preserves_constant_image() {
        let mut img = Mask::new(8, 8);
        img.data.fill(7.0);
        let out = img.resize(3, 5);
        assert!(out.data.iter().all(|v| (v - 7.0).abs() < 1e-5));
    }

    #[test]
    fn area_resize_averages_the_covered_source_pixels() {
        let row = |v: &[f32]| Mask {
            w: v.len(),
            h: 1,
            data: v.to_vec(),
        };
        // whole pixels: 4 → 2 averages pairs
        assert_eq!(
            row(&[0.0, 10.0, 20.0, 40.0]).resize_area(2, 1).data,
            [5.0, 30.0]
        );
        // 3 → 2: each destination pixel covers 1.5 source pixels
        let r = row(&[0.0, 30.0, 60.0]).resize_area(2, 1).data;
        assert!(
            (r[0] - 10.0).abs() < 1e-4 && (r[1] - 50.0).abs() < 1e-4,
            "{r:?}"
        );
        // enlarging repeats pixels (nearest-like), with a blend where a cell straddles two source pixels
        assert_eq!(
            row(&[0.0, 8.0]).resize_area(4, 1).data,
            [0.0, 0.0, 8.0, 8.0]
        );
        let r = row(&[0.0, 9.0]).resize_area(3, 1).data;
        assert!(
            (r[0] - 0.0).abs() < 1e-4 && (r[1] - 4.5).abs() < 1e-4 && (r[2] - 9.0).abs() < 1e-4,
            "{r:?}"
        );
        // rounding variant
        assert_eq!(
            row(&[0.0, 1.0, 1.0, 1.0]).resize_area_u8(2, 1).data,
            [1.0, 1.0]
        ); // 0.5 → 1
    }

    #[test]
    fn warp_does_not_anti_alias() {
        // shrinking 8 → 2 with plain bilinear picks (near-)single pixels, it does not average the block
        let img = Mask {
            w: 8,
            h: 1,
            data: vec![0.0, 100.0, 0.0, 100.0, 0.0, 100.0, 0.0, 100.0],
        };
        let out = img.resize(2, 1);
        // dst(0) samples src(1.5) = avg(src1, src2) = 50; area averaging would give 25 here
        assert_eq!(out.data, [50.0, 50.0]);
        assert_eq!(img.resize_area(2, 1).data, [50.0, 50.0]);
        let img = Mask {
            w: 8,
            h: 1,
            data: vec![0.0, 0.0, 0.0, 100.0, 100.0, 0.0, 0.0, 0.0],
        };
        assert_eq!(img.resize(2, 1).data, [0.0, 0.0]); // the bright block falls between the two sample points
        assert_eq!(img.resize_area(2, 1).data, [25.0, 25.0]);
    }
}
