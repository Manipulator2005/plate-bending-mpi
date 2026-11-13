//! Hermite polynomials and the 16 Bogner–Fox–Schmit functions.
//!
//! The module defines the basis of one rectangle: value, slopes and curvature
//! at a point of the reference square. Bending and moments use these values as they are.

use crate::errors::ProjectError;
use crate::errors::ProjectResult;

/// Gauss–Legendre nodes on \[0, 1\], computed in advance.
pub const GAUSS_POINTS: [f64; 4] = [
    0.069_431_844_202_973_71,
    0.330_009_478_207_571_87,
    0.669_990_521_792_428_1,
    0.930_568_155_797_026_3,
];

/// Gauss–Legendre weights on \[0, 1\], computed in advance.
pub const GAUSS_WEIGHTS: [f64; 4] = [
    0.173_927_422_568_726_93,
    0.326_072_577_431_273_07,
    0.326_072_577_431_273_07,
    0.173_927_422_568_726_93,
];

/// Number of quadrature nodes in one direction.
/// It matches the length of [`GAUSS_POINTS`] and [`GAUSS_WEIGHTS`].
pub const N_GAUSS: usize = GAUSS_POINTS.len();

/// Corners of the reference square in a fixed order.
pub const CORNERS: [(usize, usize); 4] = [(0, 0), (1, 0), (1, 1), (0, 1)];

/// Cubic Hermite polynomials.
#[derive(Debug, Clone, Copy)]
pub struct Hermite {
    pub h: [f64; 2],
    pub d_h: [f64; 2],
    pub dd_h: [f64; 2],
    pub g: [f64; 2],
    pub d_g: [f64; 2],
    pub dd_g: [f64; 2],
}

/// Basis functions and their derivatives.
#[derive(Debug, Clone, Copy)]
pub struct Basis {
    pub n: [f64; 16],
    pub nx: [f64; 16],
    pub ny: [f64; 16],
    /// Curvature row `(N_xx, N_yy, 2 N_xy)`.
    pub b: [[f64; 3]; 16],
}

/// hermite(t: f64) -> Hermite
///
/// Cubic Hermite polynomials and their first and second derivatives.
///
/// # Arguments
/// - `t`: Coordinate on the reference interval from 0 to 1.
///
/// # Description
/// One direction of the Bogner–Fox–Schmit rectangle is a product of these
/// polynomials. `h` carries the function value at an end of the interval
/// and `g` carries the slope. The derivatives are taken with respect to
/// the reference coordinate, before scaling by the element width.
///
/// # Returns
/// - `Hermite`: Values and derivatives of `H` and `G` at `t`.
///
/// # Example
/// ```
/// use plate_bending::BfsAndGeometry::bfs::hermite;
///
/// let left = hermite(0.0);
/// assert_eq!(left.h[0], 1.0);
/// assert_eq!(left.h[1], 0.0);
/// ```
pub fn hermite(t: f64) -> Hermite {
    let t2 = t * t;
    let t3 = t2 * t;
    Hermite {
        h: [1.0 - 3.0 * t2 + 2.0 * t3, 3.0 * t2 - 2.0 * t3],
        d_h: [-6.0 * t + 6.0 * t2, 6.0 * t - 6.0 * t2],
        dd_h: [-6.0 + 12.0 * t, 6.0 - 12.0 * t],
        g: [t - 2.0 * t2 + t3, -t2 + t3],
        d_g: [1.0 - 4.0 * t + 3.0 * t2, -2.0 * t + 3.0 * t2],
        dd_g: [-4.0 + 6.0 * t, -2.0 + 6.0 * t],
    }
}

/// One-axis factor of a BFS function: value, first derivative and second derivative.
/// `slope = true` selects `h G` instead of `H`.
fn axis_factor(p: &Hermite, end: usize, slope: bool, h: f64) -> [f64; 3] {
    if slope {
        [h * p.g[end], p.d_g[end], p.dd_g[end] / h]
    } else {
        [p.h[end], p.d_h[end] / h, p.dd_h[end] / (h * h)]
    }
}

/// basis_at(xi: f64, eta: f64, hx: f64, hy: f64) -> Result<Basis, ProjectError>
///
/// Sixteen Bogner–Fox–Schmit functions of one rectangle.
///
/// # Arguments
/// - `xi`: Reference coordinate along `x`, from 0 to 1.
/// - `eta`: Reference coordinate along `y`, from 0 to 1.
/// - `hx`: Element width. Must be finite and positive.
/// - `hy`: Element height. Must be finite and positive.
///
/// # Description
/// Each corner stores `w`, `w_x`, `w_y` and `w_xy`, in that order.
/// Corners run `(0,0)`, `(1,0)`, `(1,1)`, `(0,1)`. Physical derivatives
/// are scaled by `hx` and `hy`, so a slope degree of freedom is a true
/// derivative and not a reference derivative. The curvature row is
/// `(N_xx, N_yy, 2 N_xy)`.
///
/// # Returns
/// - `Basis`: Values `n`, derivatives `nx` and `ny`, and curvature `b`.
///
/// # Example
/// ```
/// use plate_bending::BfsAndGeometry::bfs::basis_at;
///
/// let basis = basis_at(0.0, 0.0, 1.0, 1.0).unwrap();
/// assert!((basis.n[0] - 1.0).abs() < 1e-12);
/// ```
pub fn basis_at(xi: f64, eta: f64, hx: f64, hy: f64) -> ProjectResult<Basis> {
    if !hx.is_finite() || !hy.is_finite() || hx <= 0.0 || hy <= 0.0 {
        return Err(ProjectError::InvalidArgs(
            "размеры элемента hx и hy должны быть конечными и положительными".into(),
        ));
    }
    if !(0.0..=1.0).contains(&xi) || !(0.0..=1.0).contains(&eta) {
        return Err(ProjectError::OutOfBounds(
            "координаты на эталонном квадрате кси и эта должны лежать в [0, 1]".into(),
        ));
    }
    let px = hermite(xi);
    let py = hermite(eta);
    let slopes = [(false, false), (true, false), (false, true), (true, true)];
    let mut basis = Basis {
        n: [0.0; 16],
        nx: [0.0; 16],
        ny: [0.0; 16],
        b: [[0.0; 3]; 16],
    };
    for (k, (a, b)) in CORNERS.into_iter().enumerate() {
        for (offset, (sx, sy)) in slopes.into_iter().enumerate() {
            let fx = axis_factor(&px, a, sx, hx);
            let fy = axis_factor(&py, b, sy, hy);
            let r = 4 * k + offset;
            basis.n[r] = fx[0] * fy[0];
            basis.nx[r] = fx[1] * fy[0];
            basis.ny[r] = fx[0] * fy[1];
            basis.b[r] = [fx[2] * fy[0], fx[0] * fy[2], 2.0 * fx[1] * fy[1]];
        }
    }
    Ok(basis)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn close(got: f64, want: f64, tol: f64) -> bool {
        (got - want).abs() / want.abs().max(1.0) <= tol
    }

    #[test]
    fn hermite_ends_match_the_table() {
        let (p0, p1) = (hermite(0.0), hermite(1.0));
        for e in 0..2 {
            let one = |k: usize| if k == e { 1.0 } else { 0.0 };
            assert_eq!(
                [p0.h[e], p1.h[e], p0.d_h[e], p1.d_h[e]],
                [one(0), one(1), 0.0, 0.0]
            );
            assert_eq!(
                [p0.g[e], p1.g[e], p0.d_g[e], p1.d_g[e]],
                [0.0, 0.0, one(0), one(1)]
            );
        }
    }

    #[test]
    fn gauss_constants_follow_the_formula() {
        let outer = ((3.0 + 2.0 * (6.0_f64 / 5.0).sqrt()) / 7.0).sqrt();
        let inner = ((3.0 - 2.0 * (6.0_f64 / 5.0).sqrt()) / 7.0).sqrt();
        let s = [-outer, -inner, inner, outer];
        let w_out = (18.0 - 30.0_f64.sqrt()) / 36.0;
        let w_in = (18.0 + 30.0_f64.sqrt()) / 36.0;
        let w = [w_out, w_in, w_in, w_out];
        for k in 0..4 {
            assert!(close(GAUSS_POINTS[k], (1.0 + s[k]) / 2.0, 1e-15));
            assert!(close(GAUSS_WEIGHTS[k], w[k] / 2.0, 1e-15));
        }
    }

    /// Nodal values `w`, `w_x`, `w_y`, `w_xy` of `f` at the corners of one rectangle.
    fn nodal(f: &dyn Fn(f64, f64) -> [f64; 4], x0: f64, y0: f64, hx: f64, hy: f64) -> [f64; 16] {
        let mut d = [0.0; 16];
        for (k, (a, b)) in CORNERS.into_iter().enumerate() {
            let v = f(x0 + a as f64 * hx, y0 + b as f64 * hy);
            d[4 * k..4 * k + 4].copy_from_slice(&v);
        }
        d
    }

    /// `(w, w_x, w_y, w_xy, w_xx, w_yy)` of the BFS field at one point.
    fn field(d: &[f64; 16], xi: f64, eta: f64, hx: f64, hy: f64) -> [f64; 6] {
        let bs = basis_at(xi, eta, hx, hy).unwrap();
        let mut out = [0.0; 6];
        for (r, &dr) in d.iter().enumerate() {
            let [bxx, byy, bxy2] = bs.b[r];
            let parts = [bs.n[r], bs.nx[r], bs.ny[r], bxy2 / 2.0, bxx, byy];
            for (o, p) in out.iter_mut().zip(parts) {
                *o += dr * p;
            }
        }
        out
    }

    #[test]
    fn bilinear_field_is_reproduced_on_a_wide_rectangle() {
        let f = |x: f64, y: f64| {
            [
                1.0 + 2.0 * x + 3.0 * y + 4.0 * x * y,
                2.0 + 4.0 * y,
                3.0 + 4.0 * x,
                4.0,
            ]
        };
        let d = nodal(&f, 0.0, 0.0, 2.0, 1.0);
        assert_eq!(
            d,
            [
                1.0, 2.0, 3.0, 4.0, 5.0, 2.0, 11.0, 4.0, 16.0, 6.0, 11.0, 4.0, 4.0, 6.0, 3.0, 4.0
            ]
        );
        let got = field(&d, 0.25, 0.25, 2.0, 1.0);
        for (g, w) in got.iter().zip([3.25, 3.0, 5.0, 4.0, 0.0, 0.0]) {
            assert!(close(*g, w, 1e-10), "got {g}, want {w}");
        }
    }

    /// `p = x^3 y^2 − 2 x^2 y^3 + x y + x + 1` and the derivatives
    /// `(p, p_x, p_y, p_xy, p_xx, p_yy)`.
    fn bicubic(x: f64, y: f64) -> [f64; 6] {
        [
            x.powi(3) * y * y - 2.0 * x * x * y.powi(3) + x * y + x + 1.0,
            3.0 * x * x * y * y - 4.0 * x * y.powi(3) + y + 1.0,
            2.0 * x.powi(3) * y - 6.0 * x * x * y * y + x,
            6.0 * x * x * y - 12.0 * x * y * y + 1.0,
            6.0 * x * y * y - 4.0 * y.powi(3),
            2.0 * x.powi(3) - 12.0 * x * x * y,
        ]
    }

    /// Nodal unknowns of the polynomial `p`: `(p, p_x, p_y, p_xy)`.
    fn bicubic_dofs(x: f64, y: f64) -> [f64; 4] {
        let p = bicubic(x, y);
        [p[0], p[1], p[2], p[3]]
    }

    #[test]
    fn bicubic_is_reproduced_inside_an_element() {
        let (x0, y0, hx, hy) = (0.3, 0.1, 0.7, 0.4);
        let d = nodal(&bicubic_dofs, x0, y0, hx, hy);
        for (xi, eta) in [(0.1, 0.9), (0.5, 0.5), (0.77, 0.23), (1.0, 0.0)] {
            let got = field(&d, xi, eta, hx, hy);
            let exact = bicubic(x0 + xi * hx, y0 + eta * hy);
            for (g, w) in got.iter().zip(exact) {
                assert!(close(*g, w, 1e-10), "got {g}, want {w}");
            }
        }
    }

    #[test]
    fn neighbours_of_different_width_agree_on_the_common_side() {
        let (hl, hr, hy) = (0.3, 0.7, 0.5);
        let left = nodal(&bicubic_dofs, 0.0, 0.0, hl, hy);
        let right = nodal(&bicubic_dofs, hl, 0.0, hr, hy);
        for eta in [0.1, 0.35, 0.6, 0.9] {
            let l = field(&left, 1.0, eta, hl, hy);
            let r = field(&right, 0.0, eta, hr, hy);
            for c in 0..3 {
                assert!(
                    close(l[c], r[c], 1e-12),
                    "component {c}: {} vs {}",
                    l[c],
                    r[c]
                );
            }
        }
    }

    #[test]
    fn bad_arguments_are_rejected() {
        assert!(basis_at(0.5, 0.5, 0.0, 1.0).is_err());
        assert!(basis_at(0.5, 0.5, 1.0, f64::NAN).is_err());
        assert!(basis_at(1.5, 0.5, 1.0, 1.0).is_err());
    }
}
