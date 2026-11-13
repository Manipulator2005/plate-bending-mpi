//! Second derivatives and moments of one rectangle.
//!
//! The module recovers the curvature of a Bogner–Fox–Schmit field at a
//! point of an element and turns it into the moments `M_x`, `M_y` and `M_xy`.

use crate::errors::ProjectError;
use crate::errors::ProjectResult;

/// Bogner–Fox–Schmit basis on \[0,1\]. Structure contains
/// BFS functions and their derivatives.
#[derive(Debug, Clone, Copy)]
pub struct BFSbasis {
    pub h0: fn(f64) -> f64,
    pub h1: fn(f64) -> f64,
    pub g0: fn(f64) -> f64,
    pub g1: fn(f64) -> f64,
    pub dh0: fn(f64) -> f64,
    pub dh1: fn(f64) -> f64,
    pub dg0: fn(f64) -> f64,
    pub dg1: fn(f64) -> f64,
    pub ddh0: fn(f64) -> f64,
    pub ddh1: fn(f64) -> f64,
    pub ddg0: fn(f64) -> f64,
    pub ddg1: fn(f64) -> f64,
}

impl BFSbasis {
    pub fn new() -> Self {
        Self {
            h0: |t| 1.0 - 3.0 * t * t + 2.0 * t * t * t,
            h1: |t| 3.0 * t * t - 2.0 * t * t * t,
            g0: |t| t - 2.0 * t * t + t * t * t,
            g1: |t| -t * t + t * t * t,
            dh0: |t| -6.0 * t + 6.0 * t * t,
            dh1: |t| 6.0 * t - 6.0 * t * t,
            dg0: |t| 1.0 - 4.0 * t + 3.0 * t * t,
            dg1: |t| -2.0 * t + 3.0 * t * t,
            ddh0: |t| -6.0 + 12.0 * t,
            ddh1: |t| 6.0 - 12.0 * t,
            ddg0: |t| -4.0 + 6.0 * t,
            ddg1: |t| -2.0 + 6.0 * t,
        }
    }

    /// Second derivatives \((w_{xx}, w_{yy}, w_{xy})\) of one rectangle.
    ///
    /// `d` holds the 16 coefficients of that rectangle: corners
    /// \((0,0),\ (1,0),\ (1,1),\ (0,1)\), and inside each corner
    /// \(w,\ w_x,\ w_y,\ w_{xy}\). `xi` and `eta` are the reference
    /// coordinates of the sample point.
    pub fn second_derivatives(
        &self,
        d: &[f64],
        hx: f64,
        hy: f64,
        xi: f64,
        eta: f64,
    ) -> ProjectResult<[f64; 3]> {
        if d.len() != 16 {
            return Err(ProjectError::DimensionMismatch(
                "second-derivative recovery expects 16 coefficients of one rectangle".into(),
            ));
        }
        if !hx.is_finite() || !hy.is_finite() || hx <= 0.0 || hy <= 0.0 {
            return Err(ProjectError::InvalidArgs(
                "element widths hx and hy must be finite and positive".into(),
            ));
        }
        if !(0.0..=1.0).contains(&xi) || !(0.0..=1.0).contains(&eta) {
            return Err(ProjectError::OutOfBounds(
                "reference coordinates xi and eta must lie in [0, 1]".into(),
            ));
        }
        if d.iter().any(|value| !value.is_finite()) {
            return Err(ProjectError::Numerical(
                "second-derivative coefficients must be finite".into(),
            ));
        }

        let h = [self.h0, self.h1];
        let dh = [self.dh0, self.dh1];
        let ddh = [self.ddh0, self.ddh1];
        let g = [self.g0, self.g1];
        let dg = [self.dg0, self.dg1];
        let ddg = [self.ddg0, self.ddg1];
        let corners = [(0, 0), (1, 0), (1, 1), (0, 1)];
        let mut wxx = 0.0;
        let mut wyy = 0.0;
        let mut wxy = 0.0;
        for (k, (a, b)) in corners.into_iter().enumerate() {
            let dw = d[4 * k];
            let dx = d[4 * k + 1];
            let dy = d[4 * k + 2];
            let dxy = d[4 * k + 3];
            wxx += dw * ddh[a](xi) * h[b](eta) / (hx * hx)
                + dx * ddg[a](xi) * h[b](eta) / hx
                + dy * hy * ddh[a](xi) * g[b](eta) / (hx * hx)
                + dxy * hy * ddg[a](xi) * g[b](eta) / hx;
            wyy += dw * h[a](xi) * ddh[b](eta) / (hy * hy)
                + dx * hx * g[a](xi) * ddh[b](eta) / (hy * hy)
                + dy * h[a](xi) * ddg[b](eta) / hy
                + dxy * hx * g[a](xi) * ddg[b](eta) / hy;
            wxy += dw * dh[a](xi) * dh[b](eta) / (hx * hy)
                + dx * dg[a](xi) * dh[b](eta) / hy
                + dy * dh[a](xi) * dg[b](eta) / hx
                + dxy * dg[a](xi) * dg[b](eta);
        }
        Ok([wxx, wyy, wxy])
    }

    /// get_moments(d, hx, hy, xi, eta, flexural, nu) -> Result<\[f64; 3\], ProjectError>
    ///
    /// Bending moments of one rectangle at a reference point.
    ///
    /// # Arguments
    /// - `d`: Sixteen coefficients of the rectangle.
    /// - `hx`: Element width. Must be finite and positive.
    /// - `hy`: Element height. Must be finite and positive.
    /// - `xi`: Reference coordinate along `x`, from 0 to 1.
    /// - `eta`: Reference coordinate along `y`, from 0 to 1.
    /// - `flexural`: Flexural rigidity `D`. Must be positive.
    /// - `nu`: Poisson ratio. Must lie in `(-1, 1/2)`.
    ///
    /// # Description
    /// The second derivatives of the Bogner–Fox–Schmit field are recovered
    /// at `(xi, eta)`. The moments then follow the isotropic plate law
    /// `M_x = -D (w_xx + nu w_yy)`, `M_y = -D (nu w_xx + w_yy)` and
    /// `M_xy = -D (1 - nu) w_xy`.
    ///
    /// # Returns
    /// - `[f64; 3]`: The triple `(M_x, M_y, M_xy)`.
    ///
    /// # Example
    /// ```
    /// use plate_bending::ReductionAndSolution::moments::BFSbasis;
    ///
    /// let basis = BFSbasis::new();
    /// let mut d = [0.0; 16];
    /// d[0] = 1.0;
    /// d[4] = 1.0;
    /// d[8] = 1.0;
    /// d[12] = 1.0;
    /// let moments = basis
    ///     .get_moments(&d, 1.0, 1.0, 0.5, 0.5, 1.0, 0.3)
    ///     .unwrap();
    /// assert!(moments.iter().all(|value| value.abs() < 1e-10));
    /// ```
    pub fn get_moments(
        &self,
        d: &[f64],
        hx: f64,
        hy: f64,
        xi: f64,
        eta: f64,
        flexural: f64,
        nu: f64,
    ) -> ProjectResult<[f64; 3]> {
        if !flexural.is_finite() || flexural <= 0.0 || !(-1.0 < nu && nu < 0.5) {
            return Err(ProjectError::InvalidArgs(
                "flexural rigidity must be positive and Poisson ratio must lie in (-1, 1/2)".into(),
            ));
        }
        let [wxx, wyy, wxy] = self.second_derivatives(d, hx, hy, xi, eta)?;
        Ok([
            -flexural * (wxx + nu * wyy),
            -flexural * (nu * wxx + wyy),
            -flexural * (1.0 - nu) * wxy,
        ])
    }
}

impl Default for BFSbasis {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::BFSbasis;

    #[test]
    fn hermite_matches_the_end_conditions() {
        let basis = BFSbasis::new();
        assert!(((basis.h0)(0.0) - 1.0).abs() < 1e-14);
        assert!((basis.h0)(1.0).abs() < 1e-14);
        assert!((basis.dh0)(0.0).abs() < 1e-14);
        assert!((basis.dh0)(1.0).abs() < 1e-14);
        assert!((basis.h1)(0.0).abs() < 1e-14);
        assert!(((basis.h1)(1.0) - 1.0).abs() < 1e-14);
        assert!((basis.g0)(0.0).abs() < 1e-14);
        assert!((basis.g0)(1.0).abs() < 1e-14);
        assert!(((basis.dg0)(0.0) - 1.0).abs() < 1e-14);
        assert!((basis.dg0)(1.0).abs() < 1e-14);
        assert!((basis.dg1)(0.0).abs() < 1e-14);
        assert!(((basis.dg1)(1.0) - 1.0).abs() < 1e-14);
    }

    #[test]
    fn bilinear_field_has_the_known_moments() {
        let d = [
            1.0, 2.0, 3.0, 4.0, 5.0, 2.0, 11.0, 4.0, 16.0, 6.0, 11.0, 4.0, 4.0, 6.0, 3.0, 4.0,
        ];
        let moments = BFSbasis::new()
            .get_moments(&d, 2.0, 1.0, 0.25, 0.25, 1.0, 0.3)
            .expect("bilinear field");
        let exact = [0.0, 0.0, -2.8];
        let scale = exact
            .iter()
            .map(|value| f64::abs(*value))
            .fold(1.0_f64, f64::max);
        for (got, want) in moments.iter().zip(exact) {
            assert!((got - want).abs() / scale <= 1e-10);
        }
    }
}
