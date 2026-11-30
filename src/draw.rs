//! Tiny drawing helpers for the face debugger (RGB, in place).

use crate::imgops::{Img, Mask};

pub type Color = [f32; 3];

fn put(img: &mut Img, x: i64, y: i64, c: Color) {
    if x >= 0 && y >= 0 && (x as usize) < img.w && (y as usize) < img.h {
        let o = (y as usize * img.w + x as usize) * 3;
        img.data[o..o + 3].copy_from_slice(&c);
    }
}

pub fn disc(img: &mut Img, cx: i64, cy: i64, radius: i64, c: Color) {
    for dy in -radius..=radius {
        for dx in -radius..=radius {
            if dx * dx + dy * dy <= radius * radius {
                put(img, cx + dx, cy + dy, c);
            }
        }
    }
}

pub fn line(img: &mut Img, a: (i64, i64), b: (i64, i64), thickness: i64, c: Color) {
    let steps = (b.0 - a.0).abs().max((b.1 - a.1).abs()).max(1);
    let r = (thickness / 2).max(0);
    for i in 0..=steps {
        let x = a.0 + (b.0 - a.0) * i / steps;
        let y = a.1 + (b.1 - a.1) * i / steps;
        if r == 0 {
            put(img, x, y, c);
        } else {
            disc(img, x, y, r, c);
        }
    }
}

pub fn rect(img: &mut Img, a: (i64, i64), b: (i64, i64), thickness: i64, c: Color) {
    line(img, (a.0, a.1), (b.0, a.1), thickness, c);
    line(img, (b.0, a.1), (b.0, b.1), thickness, c);
    line(img, (b.0, b.1), (a.0, b.1), thickness, c);
    line(img, (a.0, b.1), (a.0, a.1), thickness, c);
}

/// Outline of a binary mask (pixels that are set and touch an unset one).
pub fn contour(img: &mut Img, mask: &Mask, thickness: i64, c: Color) {
    let set = |x: i64, y: i64| {
        x >= 0
            && y >= 0
            && (x as usize) < mask.w
            && (y as usize) < mask.h
            && mask.data[y as usize * mask.w + x as usize] > 0.5
    };
    let r = (thickness / 2).max(0);
    for y in 0..mask.h as i64 {
        for x in 0..mask.w as i64 {
            if set(x, y) && !(set(x - 1, y) && set(x + 1, y) && set(x, y - 1) && set(x, y + 1)) {
                if r == 0 {
                    put(img, x, y, c);
                } else {
                    disc(img, x, y, r, c);
                }
            }
        }
    }
}
