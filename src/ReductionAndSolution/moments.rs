//! Вторые производные и моменты одного прямоугольника.
//!
//! Модуль восстанавливает кривизну поля Богонера–Фокса–Шмита в точке
//! элемента и переводит её в моменты `M_x`, `M_y` и `M_xy`.

use crate::data::Bending;
use crate::errors::ProjectError;
use crate::errors::ProjectResult;

/// Базис Богонера–Фокса–Шмита на \[0,1\]. Структура хранит
/// функции BFS и их производные.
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

    /// Вторые производные \((w_{xx}, w_{yy}, w_{xy})\) одного прямоугольника.
    ///
    /// `d` хранит 16 коэффициентов этого прямоугольника: углы
    /// \((0,0),\ (1,0),\ (1,1),\ (0,1)\), а внутри угла
    /// \(w,\ w_x,\ w_y,\ w_{xy}\). `point` — размеры прямоугольника
    /// и эталонные координаты точки.
    pub fn second_derivatives(&self, d: &[f64], point: ElementPoint) -> ProjectResult<[f64; 3]> {
        let ElementPoint { hx, hy, xi, eta } = point;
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

    /// get_moments(d, point, bending) -> Result<\[f64; 3\], ProjectError>
    ///
    /// Изгибающие моменты одного прямоугольника в эталонной точке.
    ///
    /// # Arguments
    /// - `d`: шестнадцать коэффициентов прямоугольника.
    /// - `point`: размеры прямоугольника и эталонная точка.
    /// - `bending`: изгибная жёсткость `D` и коэффициент Пуассона.
    ///
    /// # Description
    /// Вторые производные поля Богонера–Фокса–Шмита восстанавливаются
    /// в точке `(xi, eta)`. Моменты затем следуют закону изотропной пластины
    /// `M_x = -D (w_xx + nu w_yy)`, `M_y = -D (nu w_xx + w_yy)` и
    /// `M_xy = -D (1 - nu) w_xy`.
    ///
    /// # Returns
    /// - `[f64; 3]`: тройка `(M_x, M_y, M_xy)`.
    ///
    /// # Example
    /// ```
    /// use plate_bending::ReductionAndSolution::moments::{BFSbasis, ElementPoint};
    /// use plate_bending::data::Bending;
    ///
    /// let basis = BFSbasis::new();
    /// let mut d = [0.0; 16];
    /// d[0] = 1.0;
    /// d[4] = 1.0;
    /// d[8] = 1.0;
    /// d[12] = 1.0;
    /// let moments = basis
    ///     .get_moments(
    ///         &d,
    ///         ElementPoint {
    ///             hx: 1.0,
    ///             hy: 1.0,
    ///             xi: 0.5,
    ///             eta: 0.5,
    ///         },
    ///         Bending {
    ///             flexural: 1.0,
    ///             nu: 0.3,
    ///         },
    ///     )
    ///     .unwrap();
    /// assert!(moments.iter().all(|value| value.abs() < 1e-10));
    /// ```
    pub fn get_moments(
        &self,
        d: &[f64],
        point: ElementPoint,
        bending: Bending,
    ) -> ProjectResult<[f64; 3]> {
        bending.check()?;
        let [wxx, wyy, wxy] = self.second_derivatives(d, point)?;
        Ok([
            -bending.flexural * (wxx + bending.nu * wyy),
            -bending.flexural * (bending.nu * wxx + wyy),
            -bending.flexural * (1.0 - bending.nu) * wxy,
        ])
    }
}

/// Размеры прямоугольника и эталонная точка внутри него.
// Структура заводилась, чтобы удобнее передавать аргументы в функции.
#[derive(Clone, Copy, Debug)]
pub struct ElementPoint {
    pub hx: f64,
    pub hy: f64,
    pub xi: f64,
    pub eta: f64,
}

impl Default for BFSbasis {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::{BFSbasis, ElementPoint};
    use crate::data::Bending;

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
            .get_moments(
                &d,
                ElementPoint {
                    hx: 2.0,
                    hy: 1.0,
                    xi: 0.25,
                    eta: 0.25,
                },
                Bending {
                    flexural: 1.0,
                    nu: 0.3,
                },
            )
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
