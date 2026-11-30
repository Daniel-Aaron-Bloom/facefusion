//! Colour spaces (Lab and HSV the way OpenCV computes them), colour matching and contrast equalisation.

use super::Img;

fn srgb_to_linear(v: f32) -> f32 {
    if v <= 0.04045 {
        v / 12.92
    } else {
        ((v + 0.055) / 1.055).powf(2.4)
    }
}

fn linear_to_srgb(v: f32) -> f32 {
    if v <= 0.0031308 {
        v * 12.92
    } else {
        1.055 * v.powf(1.0 / 2.4) - 0.055
    }
}

/// OpenCV-compatible float Lab (L in 0..100) from RGB in 0..1.
pub fn rgb_to_lab(r: f32, g: f32, b: f32) -> [f32; 3] {
    let (r, g, b) = (
        srgb_to_linear(r.clamp(0.0, 1.0)),
        srgb_to_linear(g.clamp(0.0, 1.0)),
        srgb_to_linear(b.clamp(0.0, 1.0)),
    );
    let x = (0.412453 * r + 0.357580 * g + 0.180423 * b) / 0.950456;
    let y = 0.212671 * r + 0.715160 * g + 0.072169 * b;
    let z = (0.019334 * r + 0.119193 * g + 0.950227 * b) / 1.088754;
    let f = |t: f32| {
        if t > 0.008856 {
            t.cbrt()
        } else {
            7.787 * t + 16.0 / 116.0
        }
    };
    let (fx, fy, fz) = (f(x), f(y), f(z));
    let l = if y > 0.008856 {
        116.0 * y.cbrt() - 16.0
    } else {
        903.3 * y
    };
    [l, 500.0 * (fx - fy), 200.0 * (fy - fz)]
}

/// Inverse of [`rgb_to_lab`]; returns RGB in 0..1.
#[allow(clippy::excessive_precision)] // OpenCV's conversion matrix, digit for digit
pub fn lab_to_rgb(l: f32, a: f32, b: f32) -> [f32; 3] {
    let fy = (l + 16.0) / 116.0;
    let (fx, fz) = (fy + a / 500.0, fy - b / 200.0);
    let finv = |t: f32| {
        if t > 0.206893 {
            t * t * t
        } else {
            (t - 16.0 / 116.0) / 7.787
        }
    };
    let y = if l > 8.0 { fy * fy * fy } else { l / 903.3 };
    let (x, z) = (finv(fx) * 0.950456, finv(fz) * 1.088754);
    let r = 3.240479 * x - 1.537150 * y - 0.498535 * z;
    let g = -0.969256 * x + 1.875991 * y + 0.041556 * z;
    let bl = 0.055648 * x - 0.204043 * y + 1.057311 * z;
    [
        linear_to_srgb(r.clamp(0.0, 1.0)),
        linear_to_srgb(g.clamp(0.0, 1.0)),
        linear_to_srgb(bl.clamp(0.0, 1.0)),
    ]
}

/// 8-bit OpenCV Lab encoding (L*255/100, a+128, b+128) from RGB bytes.
pub fn rgb_to_lab8(rgb: [f32; 3]) -> [f32; 3] {
    let lab = rgb_to_lab(rgb[0] / 255.0, rgb[1] / 255.0, rgb[2] / 255.0);
    [
        (lab[0] * 255.0 / 100.0).round().clamp(0.0, 255.0),
        (lab[1] + 128.0).round().clamp(0.0, 255.0),
        (lab[2] + 128.0).round().clamp(0.0, 255.0),
    ]
}

pub fn lab8_to_rgb(lab: [f32; 3]) -> [f32; 3] {
    let rgb = lab_to_rgb(lab[0] * 100.0 / 255.0, lab[1] - 128.0, lab[2] - 128.0);
    [
        (rgb[0] * 255.0).round(),
        (rgb[1] * 255.0).round(),
        (rgb[2] * 255.0).round(),
    ]
}

/// OpenCV 8-bit HSV (H in 0..180) from RGB bytes.
pub fn rgb_to_hsv8(r: f32, g: f32, b: f32) -> [f32; 3] {
    let (max, min) = (r.max(g).max(b), r.min(g).min(b));
    let d = max - min;
    let s = if max > 0.0 { d / max } else { 0.0 };
    let h = if d == 0.0 {
        0.0
    } else if max == r {
        60.0 * (g - b) / d
    } else if max == g {
        120.0 + 60.0 * (b - r) / d
    } else {
        240.0 + 60.0 * (r - g) / d
    };
    [
        (if h < 0.0 { h + 360.0 } else { h } / 2.0).round(),
        (s * 255.0).round(),
        max,
    ]
}

/// `vision.match_frame_color`: nudge `target` toward `source`'s colours at several scales.
pub fn match_frame_color(source: &Img, target: &Img) -> Img {
    let n = 3;
    let mut source = source.clone();
    let equalize = |src: &Img, tgt: &Img, size: (usize, usize)| -> Img {
        let (a, b) = (
            src.resize_area_u8(size.0, size.1),
            tgt.resize_area_u8(size.0, size.1),
        );
        let mut diff = a;
        diff.data
            .iter_mut()
            .zip(&b.data)
            .for_each(|(x, y)| *x -= *y);
        let diff = diff.resize_cubic(tgt.w, tgt.h);
        let mut out = tgt.clone();
        out.data
            .iter_mut()
            .zip(&diff.data)
            .for_each(|(x, d)| *x = (*x + d).clamp(0.0, 255.0).trunc());
        out
    };
    for i in 0..n {
        // numpy.linspace(16, height, 3, endpoint = False)
        // and `normalize_resolution`: rounded (half to even) to an even number
        let size = (16.0 + (target.h as f64 - 16.0) * f64::from(i) / f64::from(n)) / 2.0;
        let size = ((size.round_ties_even() * 2.0) as usize).max(1);
        source = equalize(&source, target, (size, size));
    }
    equalize(&source, target, (target.w, target.h))
}

/// Correlation of the hue/saturation histograms, mapped from [-1, 1] to [0, 1].
pub fn histogram_difference(a: &Img, b: &Img) -> f32 {
    let hist = |img: &Img| {
        let mut h = vec![0f64; 50 * 60];
        for px in img.data.as_chunks::<3>().0 {
            let hsv = rgb_to_hsv8(px[0].round(), px[1].round(), px[2].round());
            let hb = ((hsv[0] as usize * 50) / 180).min(49);
            let sb = ((hsv[1] as usize * 60) / 256).min(59);
            h[hb * 60 + sb] += 1.0;
        }
        h
    };
    let (ha, hb) = (hist(a), hist(b));
    let n = ha.len() as f64;
    let (ma, mb) = (ha.iter().sum::<f64>() / n, hb.iter().sum::<f64>() / n);
    let (mut num, mut da, mut db) = (0.0, 0.0, 0.0);
    for (x, y) in ha.iter().zip(&hb) {
        num += (x - ma) * (y - mb);
        da += (x - ma).powi(2);
        db += (y - mb).powi(2);
    }
    let corr = if da * db > 0.0 {
        num / (da * db).sqrt()
    } else {
        1.0
    };
    ((corr + 1.0) / 2.0) as f32
}

/// OpenCV's 8-bit `RGB2Lab` (fixed-point, table driven) bit for bit. Unlike [`rgb_to_lab8`] this reproduces the
/// integer rounding of `cv2.cvtColor`, which matters wherever a later step magnifies one level of difference (CLAHE).
pub fn rgb_to_lab8_exact(rgb: [u8; 3]) -> [u8; 3] {
    const LAB_SHIFT: u32 = 12;
    const GAMMA_SHIFT: u32 = 3;
    const LAB_SHIFT2: u32 = LAB_SHIFT + GAMMA_SHIFT;
    const CBRT_TABLE: usize = 256 * 3 / 2 * (1 << GAMMA_SHIFT);
    const L_SCALE: i32 = (116 * 255 + 50) / 100;
    const L_SHIFT: i32 = -((16 * 255 * (1 << LAB_SHIFT2) + 50) / 100);
    const XYZ: [f32; 9] = [
        0.412453, 0.357580, 0.180423, 0.212671, 0.715160, 0.072169, 0.019334, 0.119193, 0.950227,
    ];
    const WHITE: [f32; 3] = [0.950456, 1.0, 1.088754];
    struct Tables {
        gamma: [u16; 256],
        cbrt: Vec<u16>,
        coeffs: [i32; 9],
    }
    static TABLES: std::sync::LazyLock<Tables> = std::sync::LazyLock::new(|| {
        let gamma = std::array::from_fn(|i| {
            let x = i as f32 * (1.0 / 255.0);
            let g = if x <= 0.04045 {
                x * (1.0 / 12.92)
            } else {
                ((f64::from(x) + 0.055) * (1.0 / 1.055)).powf(2.4) as f32
            };
            (255.0 * (1 << GAMMA_SHIFT) as f32 * g)
                .round_ties_even()
                .clamp(0.0, 65535.0) as u16
        });
        let cbrt = (0..CBRT_TABLE)
            .map(|i| {
                let x = i as f32 * (1.0 / (255.0 * (1 << GAMMA_SHIFT) as f32));
                ((1 << LAB_SHIFT2) as f32
                    * if x < 0.008856 {
                        x * 7.787 + 0.137_931_03
                    } else {
                        f64::from(x).cbrt() as f32
                    })
                .round_ties_even()
                .clamp(0.0, 65535.0) as u16
            })
            .collect();
        let mut coeffs = [0i32; 9];
        for row in 0..3 {
            let scale = (1 << LAB_SHIFT) as f32 / WHITE[row];
            for col in 0..3 {
                coeffs[row * 3 + col] = (XYZ[row * 3 + col] * scale).round_ties_even() as i32;
            }
        }
        Tables {
            gamma,
            cbrt,
            coeffs,
        }
    });
    let descale = |x: i32, n: u32| (x + (1 << (n - 1))) >> n;
    let t = &*TABLES;
    let [r, g, b] = rgb.map(|v| i32::from(t.gamma[v as usize]));
    let c = &t.coeffs;
    let f = |row: usize| {
        i32::from(
            t.cbrt[descale(
                r * c[row * 3] + g * c[row * 3 + 1] + b * c[row * 3 + 2],
                LAB_SHIFT,
            ) as usize],
        )
    };
    let (fx, fy, fz) = (f(0), f(1), f(2));
    let l = descale(L_SCALE * fy + L_SHIFT, LAB_SHIFT2);
    let a = descale(500 * (fx - fy) + 128 * (1 << LAB_SHIFT2), LAB_SHIFT2);
    let bb = descale(200 * (fy - fz) + 128 * (1 << LAB_SHIFT2), LAB_SHIFT2);
    [
        l.clamp(0, 255) as u8,
        a.clamp(0, 255) as u8,
        bb.clamp(0, 255) as u8,
    ]
}

/* ---------------- contrast limited adaptive histogram equalisation ---------------- */

/// `cv2.createCLAHE(clipLimit = 2).apply(plane)` for an 8-bit plane (8×8 tiles), following OpenCV's implementation:
/// the plane is padded (reflect-101) when it does not divide into tiles, every tile gets a clipped, redistributed
/// histogram turned into a lookup table, and each pixel interpolates bilinearly between the four nearest tiles.
pub fn clahe_u8(plane: &[u8], w: usize, h: usize, clip: f32) -> Vec<u8> {
    const TILES: usize = 8;
    const BINS: usize = 256;
    // OpenCV pads on the bottom / right whenever either side is not divisible (even the divisible one, by a full tile row)
    let (pw, ph) = if w.is_multiple_of(TILES) && h.is_multiple_of(TILES) {
        (w, h)
    } else {
        (w + TILES - w % TILES, h + TILES - h % TILES)
    };
    let reflect = |i: usize, n: usize| if i < n { i } else { 2 * (n - 1) - i };
    let padded = |x: usize, y: usize| plane[reflect(y, h) * w + reflect(x, w)];
    let (tw, th) = (pw / TILES, ph / TILES);
    let area = (tw * th) as f32;
    let clip_limit = if clip > 0.0 {
        ((clip * area / BINS as f32) as i64).max(1)
    } else {
        0
    };
    let scale = (BINS - 1) as f32 / area;

    let mut luts = vec![[0u8; BINS]; TILES * TILES];
    for ty in 0..TILES {
        for tx in 0..TILES {
            let mut hist = [0i64; BINS];
            for y in 0..th {
                for x in 0..tw {
                    hist[padded(tx * tw + x, ty * th + y) as usize] += 1;
                }
            }
            if clip_limit > 0 {
                let mut clipped = 0;
                for bin in &mut hist {
                    if *bin > clip_limit {
                        clipped += *bin - clip_limit;
                        *bin = clip_limit;
                    }
                }
                let batch = clipped / BINS as i64;
                let mut residual = clipped - batch * BINS as i64;
                for bin in &mut hist {
                    *bin += batch;
                }
                if residual != 0 {
                    let step = (BINS as i64 / residual).max(1) as usize;
                    let mut i = 0;
                    while i < BINS && residual > 0 {
                        hist[i] += 1;
                        i += step;
                        residual -= 1;
                    }
                }
            }
            let lut = &mut luts[ty * TILES + tx];
            let mut sum = 0i64;
            for (bin, out) in hist.iter().zip(lut.iter_mut()) {
                sum += bin;
                *out = (sum as f32 * scale).round_ties_even().clamp(0.0, 255.0) as u8;
            }
        }
    }

    // bilinear interpolation between the four surrounding tile lookup tables (in f32, like OpenCV)
    let (inv_tw, inv_th) = (1.0 / tw as f32, 1.0 / th as f32);
    let axis = |n: usize, inv: f32| -> Vec<(usize, usize, f32)> {
        (0..n)
            .map(|i| {
                let f = i as f32 * inv - 0.5;
                let i1 = f.floor() as i64;
                (
                    i1.max(0) as usize,
                    ((i1 + 1) as usize).min(TILES - 1),
                    f - i1 as f32,
                )
            })
            .collect()
    };
    let (xs, ys) = (axis(w, inv_tw), axis(h, inv_th));
    let mut out = vec![0u8; w * h];
    for (y, &(ty1, ty2, ya)) in ys.iter().enumerate() {
        for (x, &(tx1, tx2, xa)) in xs.iter().enumerate() {
            let v = plane[y * w + x] as usize;
            let (xa1, ya1) = (1.0 - xa, 1.0 - ya);
            let l = |ty: usize, tx: usize| f32::from(luts[ty * TILES + tx][v]);
            let top = l(ty1, tx1) * xa1 + l(ty1, tx2) * xa;
            let bottom = l(ty2, tx1) * xa1 + l(ty2, tx2) * xa;
            // cvRound: ties go to the even neighbour (the weights are multiples of 1/8, so exact ties are common)
            out[y * w + x] = (top * ya1 + bottom * ya)
                .round_ties_even()
                .clamp(0.0, 255.0) as u8;
        }
    }
    out
}

/// Conditional contrast optimisation: crops whose mean lightness is below 30 (of 255) get CLAHE on the Lab
/// lightness channel. The landmarkers feed OpenCV's BGR crops into an "RGB" conversion, so the channels given here must
/// be in that same (BGR) order for the darkness test to agree with the reference. Crops that are bright enough are returned
/// untouched (a Lab round trip would only add rounding noise).
pub fn optimize_contrast(img: &Img) -> Img {
    let pixels = img.w * img.h;
    let byte = |v: f32| v.round().clamp(0.0, 255.0) as u8;
    let lab: Vec<[u8; 3]> = img
        .data
        .as_chunks::<3>()
        .0
        .iter()
        .map(|p| rgb_to_lab8_exact([byte(p[0]), byte(p[1]), byte(p[2])]))
        .collect();
    let mean = lab.iter().map(|p| f32::from(p[0])).sum::<f32>() / pixels as f32;
    if mean >= 30.0 {
        return img.clone();
    }
    tracing::debug!("dark landmarker crop (mean lightness {mean:.1} of 255): applying CLAHE");
    let plane: Vec<u8> = lab.iter().map(|p| p[0]).collect();
    let equalised = clahe_u8(&plane, img.w, img.h, 2.0);
    let mut out = Img::new(img.w, img.h);
    for ((px, p), lightness) in out.pixels_mut().iter_mut().zip(&lab).zip(&equalised) {
        *px = lab8_to_rgb([f32::from(*lightness), f32::from(p[1]), f32::from(p[2])]);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn clahe_fixture() -> serde_json::Value {
        serde_json::from_str(include_str!("../../tests/fixtures/clahe.json")).unwrap()
    }

    fn bytes(v: &serde_json::Value) -> Vec<u8> {
        v.as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_u64().unwrap() as u8)
            .collect()
    }

    #[test]
    fn clahe_matches_opencv() {
        for case in clahe_fixture()["planes"].as_array().unwrap() {
            let (w, h) = (
                case["w"].as_u64().unwrap() as usize,
                case["h"].as_u64().unwrap() as usize,
            );
            let got = clahe_u8(&bytes(&case["input"]), w, h, 2.0);
            let want = bytes(&case["output"]);
            let diffs: Vec<_> = got
                .iter()
                .zip(&want)
                .enumerate()
                .filter(|(_, (a, b))| a != b)
                .map(|(i, (a, b))| (i % w, i / w, *a, *b))
                .collect();
            if w % 8 == 0 && h % 8 == 0 {
                // the landmarker crops (256x256) are tile-aligned: bit-exact
                assert!(
                    diffs.is_empty(),
                    "{w}x{h}: {} pixels differ, first (x, y, got, want): {:?}",
                    diffs.len(),
                    &diffs[..diffs.len().min(8)]
                );
            } else {
                // padded planes: a handful of pixels land on the other side of a rounding tie (off by one level)
                assert!(
                    diffs.len() * 200 <= got.len() && diffs.iter().all(|d| d.2.abs_diff(d.3) <= 1),
                    "{w}x{h}: {} pixels differ: {:?}",
                    diffs.len(),
                    &diffs[..diffs.len().min(8)]
                );
            }
        }
    }

    #[test]
    fn optimize_contrast_matches_opencv() {
        let fixture = clahe_fixture();
        let cases = fixture["contrast"].as_array().unwrap();
        for (case, dark) in cases.iter().zip([true, false]) {
            let (w, h) = (
                case["w"].as_u64().unwrap() as usize,
                case["h"].as_u64().unwrap() as usize,
            );
            let mut img = Img::new(w, h);
            img.data = bytes(&case["input"])
                .iter()
                .map(|v| f32::from(*v))
                .collect();
            let want = bytes(&case["output"]);
            let got = optimize_contrast(&img);
            // Dark crop: within a level or so of OpenCV (its inverse Lab→RGB uses an interpolated gamma table).
            // Bright crop: the reference round-trips through Lab (rounding noise); we skip that, so allow a few levels.
            let worst = got
                .data
                .iter()
                .zip(&want)
                .map(|(a, b)| (a - f32::from(*b)).abs())
                .fold(0.0, f32::max);
            assert!(
                worst <= if dark { 2.0 } else { 3.0 },
                "dark={dark}: worst difference {worst}"
            );
            if dark {
                assert_ne!(got.data, img.data, "a dark crop must be equalised");
            } else {
                assert_eq!(got.data, img.data);
            }
        }
    }

    #[test]
    fn lab8_matches_opencv() {
        let fixture = clahe_fixture();
        let (rgb, lab) = (bytes(&fixture["lab"]["rgb"]), bytes(&fixture["lab"]["lab"]));
        let (mut off, mut total) = (Vec::new(), 0);
        for (c, want) in rgb
            .as_chunks::<3>()
            .0
            .iter()
            .zip(lab.as_chunks::<3>().0.iter())
        {
            total += 1;
            let got = rgb_to_lab8_exact([c[0], c[1], c[2]]);
            if got != [want[0], want[1], want[2]] {
                off.push((c.to_vec(), want.to_vec(), got));
            }
        }
        // Dark colours (what the CLAHE path acts on) are bit-exact; a few mid-bright ones land one level away in L.
        assert!(
            off.iter().all(|(_, want, got)| want[0] >= 100
                && want[0].abs_diff(got[0]) <= 1
                && want[1..] == got[1..]),
            "unexpected differences: {off:?}"
        );
        assert!(off.len() * 500 <= total, "{} of {total} differ", off.len());
    }
}
