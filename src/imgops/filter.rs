//! Blurring and morphology on whole images.

use super::{Border, Image, Mask};

impl Mask {
    /// Elementwise minimum erosion with a 3x3 ellipse (which OpenCV defines as a plus shape).
    pub fn erode_cross(&self, iterations: usize) -> Mask {
        let mut cur = self.clone();
        for _ in 0..iterations {
            let mut next = cur.clone();
            for (y, row) in next.rows_mut().enumerate() {
                for (x, [value]) in row.iter_mut().enumerate() {
                    let (x, y) = (x as i64, y as i64);
                    let mut m = cur.px(x, y, 0, Border::Replicate);
                    for (dx, dy) in [(-1, 0), (1, 0), (0, -1), (0, 1)] {
                        m = m.min(cur.px(x + dx, y + dy, 0, Border::Replicate));
                    }
                    *value = m;
                }
            }
            cur = next;
        }
        cur
    }
}

impl<const C: usize> Image<C> {
    pub fn gaussian_blur(&self, sigma: f64) -> Self {
        if sigma <= 0.0 {
            return self.clone();
        }
        let radius = (sigma * 4.0).ceil() as i64;
        let mut kernel: Vec<f32> = (-radius..=radius)
            .map(|i| (-(i * i) as f64 / (2.0 * sigma * sigma)).exp() as f32)
            .collect();
        let sum: f32 = kernel.iter().sum();
        for k in &mut kernel {
            *k /= sum;
        }
        let pass = |src: &Self, horizontal: bool| {
            let mut out = Image::<C>::new(src.w, src.h);
            for (y, row) in out.rows_mut().enumerate() {
                for (x, pixel) in row.iter_mut().enumerate() {
                    for (ch, value) in pixel.iter_mut().enumerate() {
                        let mut acc = 0.0;
                        for (i, k) in kernel.iter().enumerate() {
                            let o = i as i64 - radius;
                            // BORDER_REFLECT_101 like cv2
                            let (px, py) = if horizontal {
                                (reflect(x as i64 + o, src.w as i64) as usize, y)
                            } else {
                                (x, reflect(y as i64 + o, src.h as i64) as usize)
                            };
                            acc += k * src.row(py)[px][ch];
                        }
                        *value = acc;
                    }
                }
            }
            out
        };
        pass(&pass(self, true), false)
    }
}

fn reflect(i: i64, n: i64) -> i64 {
    if n == 1 {
        return 0;
    }
    let mut i = i;
    while i < 0 || i >= n {
        if i < 0 {
            i = -i;
        }
        if i >= n {
            i = 2 * (n - 1) - i;
        }
    }
    i
}
