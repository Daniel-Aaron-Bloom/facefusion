//! Points and the 2x3 affine transforms that move them (warps, crops, face alignment).

/// A point: `[x, y]`.
pub type P2 = [f64; 2];

/// A 2x3 affine transform, row-major: `[a b tx; c d ty]`. Maps source coordinates to destination coordinates.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Affine([f64; 6]);

impl Affine {
    pub const fn from_rows(rows: [f64; 6]) -> Self {
        Self(rows)
    }

    pub const fn rows(&self) -> [f64; 6] {
        self.0
    }

    /// The same transform for a picture `k` times as large (every entry scales, the translation included).
    pub fn scaled(&self, k: f64) -> Self {
        Self(self.0.map(|v| v * k))
    }

    pub fn apply(&self, x: f64, y: f64) -> (f64, f64) {
        let m = &self.0;
        (m[0] * x + m[1] * y + m[2], m[3] * x + m[4] * y + m[5])
    }

    pub fn map_points<const N: usize>(&self, points: &[P2; N]) -> [P2; N] {
        points.map(|p| {
            let (x, y) = self.apply(p[0], p[1]);
            [x, y]
        })
    }

    pub fn inverse(&self) -> Self {
        let m = &self.0;
        let det = m[0] * m[4] - m[1] * m[3];
        let (a, b, c, d) = (m[4] / det, -m[1] / det, -m[3] / det, m[0] / det);
        Self([a, b, -(a * m[2] + b * m[5]), c, d, -(c * m[2] + d * m[5])])
    }

    /// Apply `self`, then `next`.
    pub fn then(&self, next: &Self) -> Self {
        let (first, then) = (&self.0, &next.0);
        Self([
            then[0] * first[0] + then[1] * first[3],
            then[0] * first[1] + then[1] * first[4],
            then[0] * first[2] + then[1] * first[5] + then[2],
            then[3] * first[0] + then[4] * first[3],
            then[3] * first[1] + then[4] * first[4],
            then[3] * first[2] + then[4] * first[5] + then[5],
        ])
    }

    /// Apply `self`, then move everything by `(dx, dy)`.
    pub fn then_translate(&self, dx: f64, dy: f64) -> Self {
        let mut rows = self.0;
        rows[2] += dx;
        rows[5] += dy;
        Self(rows)
    }

    /// Size of the smallest box that holds a `w × h` rectangle after the linear part of the transform.
    pub fn bounds_of(&self, w: f64, h: f64) -> (f64, f64) {
        let m = &self.0;
        (
            m[0].abs() * w + m[1].abs() * h,
            m[3].abs() * w + m[4].abs() * h,
        )
    }

    /// Rotation about `center` by `angle_deg` (OpenCV's `getRotationMatrix2D` with scale 1).
    pub fn rotation(center: (f64, f64), angle_deg: f64) -> Self {
        let (sin, cos) = angle_deg.to_radians().sin_cos();
        Self([
            cos,
            sin,
            (1.0 - cos) * center.0 - sin * center.1,
            -sin,
            cos,
            sin * center.0 + (1.0 - cos) * center.1,
        ])
    }

    /// Least-squares similarity (rotation + uniform scale + translation); what
    /// `cv2.estimateAffinePartial2D` converges to when every point is an inlier.
    pub fn similarity(src: &[P2], dst: &[P2]) -> Self {
        let n = src.len() as f64;
        let (msx, msy) = (
            src.iter().map(|p| p[0]).sum::<f64>() / n,
            src.iter().map(|p| p[1]).sum::<f64>() / n,
        );
        let (mdx, mdy) = (
            dst.iter().map(|p| p[0]).sum::<f64>() / n,
            dst.iter().map(|p| p[1]).sum::<f64>() / n,
        );
        let (mut num_a, mut num_b, mut den) = (0.0, 0.0, 0.0);
        for (s, d) in src.iter().zip(dst) {
            let (sx, sy, dx, dy) = (s[0] - msx, s[1] - msy, d[0] - mdx, d[1] - mdy);
            num_a += sx * dx + sy * dy;
            num_b += sx * dy - sy * dx;
            den += sx * sx + sy * sy;
        }
        let (a, b) = (num_a / den, num_b / den);
        Self([
            a,
            -b,
            mdx - (a * msx - b * msy),
            b,
            a,
            mdy - (b * msx + a * msy),
        ])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn invert_roundtrips() {
        let m = Affine::from_rows([0.8, -0.3, 12.0, 0.3, 0.8, -4.0]);
        let (x, y) = m.apply(5.0, 7.0);
        let (bx, by) = m.inverse().apply(x, y);
        assert!((bx - 5.0).abs() < 1e-9 && (by - 7.0).abs() < 1e-9);
    }

    #[test]
    fn similarity_recovers_known_transform() {
        let m = Affine::from_rows([1.5, -0.5, 10.0, 0.5, 1.5, 3.0]);
        let src = [
            [0.0, 0.0],
            [10.0, 0.0],
            [10.0, 10.0],
            [0.0, 10.0],
            [5.0, 3.0],
        ];
        let dst = m.map_points(&src);
        let est = Affine::similarity(&src, &dst);
        for (a, b) in m.rows().iter().zip(est.rows()) {
            assert!((a - b).abs() < 1e-9, "{a} vs {b}");
        }
    }
}
