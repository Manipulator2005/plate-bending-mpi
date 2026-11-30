//! Вязкая изгибная форма прямоугольника и её действие на пластину.
//!
//! Модуль строит матрицу одного элемента, интегрируя кривизны базиса
//! с местной вязкостью η(x, y), и применяет ту же форму к каждому
//! прямоугольнику сетки.

use crate::BfsAndGeometry::bending::{LocalMatrix, material};
use crate::BfsAndGeometry::bfs::{GAUSS_POINTS, GAUSS_WEIGHTS, basis_at};
use crate::errors::{ProjectError, ProjectResult};

fn mul3(q: &[[f64; 3]; 3], b: &[f64; 3]) -> [f64; 3] {
    std::array::from_fn(|i| q[i][0] * b[0] + q[i][1] * b[1] + q[i][2] * b[2])
}

fn dot3(a: &[f64; 3], b: &[f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn check_material(flexural: f64, nu: f64) -> ProjectResult<()> {
    if !flexural.is_finite() || flexural <= 0.0 || !(-1.0 < nu && nu < 0.5) {
        return Err(ProjectError::InvalidArgs(
            "Изгибная жёсткость должна быть положительной, а коэффициент Пуассона лежать в (−1, 1/2)".into(),
        ));
    }
    Ok(())
}

fn eta_val(x: f64, lx: f64) -> ProjectResult<f64> {
    if !lx.is_finite() || lx <= 0.0 {
        return Err(ProjectError::InvalidArgs(
            "Длина должна быть положительной и конечной".into(),
        ));
    }
    let viscosity = 0.02 * (1.0 + x / lx);
    if !viscosity.is_finite() || viscosity < 0.0 {
        return Err(ProjectError::InvalidArgs(
            "Вязкость изгиба должна быть неотрицательной и конечной".into(),
        ));
    }
    Ok(viscosity)
}

/// viscous_matrix(x0, hx, hy, lx, flexural, nu) -> Result<(LocalMatrix, \[f64; 16\]), ProjectError>
///
/// Вязкая изгибная матрица одного прямоугольника и её диагональ.
///
/// # Arguments
/// - `x0`: левый край прямоугольника.
/// - `hx`: ширина элемента. Конечная и положительная.
/// - `hy`: высота элемента. Конечная и положительная.
/// - `lx`: длина всей пластины. Конечная и положительная.
/// - `flexural`: изгибная жёсткость `D`. Положительная.
/// - `nu`: коэффициент Пуассона. Лежит в `(-1, 1/2)`.
///
/// # Description
/// Матрица — интеграл `eta(x) b(z)^T Q b(u)` по прямоугольнику.
/// В точке Гаусса `x = x0 + xi * hx`, а `eta = 0.02 * (1 + x / lx)`.
/// `Q` собирается из `D` и `nu`. Интегрирование — квадратура Гаусса
/// по четырём узлам в каждом направлении. Матрица симметрична. Диагональ
/// возвращается отдельно.
///
/// # Returns
/// - `LocalMatrix`: матрица элемента, 16 на 16.
/// - `[f64; 16]`: её диагональ.
///
/// # Example
/// ```
/// use plate_bending::BfsAndGeometry::viscous::viscous_matrix;
///
/// let (matrix, diagonal) = viscous_matrix(0.0, 1.0, 1.0, 1.0, 1.0, 0.3).unwrap();
/// assert_eq!(matrix.len(), 16);
/// assert!(diagonal.iter().all(|value| *value > 0.0));
/// ```
pub fn viscous_matrix(
    x0: f64,
    hx: f64,
    hy: f64,
    lx: f64,
    flexural: f64,
    nu: f64,
) -> ProjectResult<(LocalMatrix, [f64; 16])> {
    check_material(flexural, nu)?;
    let q = material(flexural, nu);
    let mut k = [[0.0; 16]; 16];
    for (&xi, &wa) in GAUSS_POINTS.iter().zip(&GAUSS_WEIGHTS) {
        for (&eta, &wb) in GAUSS_POINTS.iter().zip(&GAUSS_WEIGHTS) {
            let basis = basis_at(xi, eta, hx, hy)?;
            let x = x0 + xi * hx;
            let viscosity = eta_val(x, lx)?;
            let weight = wa * wb * hx * hy * viscosity;
            for (s, bs) in basis.b.iter().enumerate() {
                let qb = mul3(&q, bs);
                for (r, br) in basis.b.iter().enumerate().take(s + 1) {
                    let value = weight * dot3(br, &qb);
                    k[r][s] += value;
                    if r != s {
                        k[s][r] += value;
                    }
                }
            }
        }
    }
    let diagonal = std::array::from_fn(|r| k[r][r]);
    Ok((k, diagonal))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(got: f64, want: f64, tol: f64) -> bool {
        (got - want).abs() / want.abs().max(1.0) <= tol
    }

    fn mat_vec(k: &LocalMatrix, u: &[f64; 16]) -> [f64; 16] {
        std::array::from_fn(|r| (0..16).map(|s| k[r][s] * u[s]).sum())
    }

    #[test]
    fn unit_square_cells_match_exact_fractions() {
        let (k, diag) = viscous_matrix(0.0, 1.0, 1.0, 1.0, 1.0, 0.3).unwrap();
        assert!(close(k[0][0], 2823.0 / 8750.0, 1e-12));
        assert!(close(k[0][4], -1521.0 / 8750.0, 1e-12));
        assert!(close(k[0][1], 58.0 / 625.0, 1e-12));
        for r in 0..16 {
            assert_eq!(diag[r], k[r][r]);
            for (s, row) in k.iter().enumerate() {
                assert_eq!(k[r][s], row[r]);
            }
        }
    }

    #[test]
    fn rigid_motions_do_not_bend_the_plate() {
        let (k, _) = viscous_matrix(0.0, 1.0, 1.0, 1.0, 1.0, 0.3).unwrap();
        let fields: [fn(f64, f64) -> [f64; 4]; 3] = [
            |_, _| [1.0, 0.0, 0.0, 0.0],
            |x, _| [x, 1.0, 0.0, 0.0],
            |_, y| [y, 0.0, 1.0, 0.0],
        ];
        for f in fields {
            let mut u = [0.0; 16];
            for (c, (a, b)) in crate::BfsAndGeometry::bfs::CORNERS.into_iter().enumerate() {
                u[4 * c..4 * c + 4].copy_from_slice(&f(a as f64, b as f64));
            }
            assert!(mat_vec(&k, &u).iter().all(|v| v.abs() <= 1e-12));
        }
        let mut twist = [0.0; 16];
        for (c, (a, b)) in crate::BfsAndGeometry::bfs::CORNERS.into_iter().enumerate() {
            let (x, y) = (a as f64, b as f64);
            twist[4 * c..4 * c + 4].copy_from_slice(&[x * y, y, x, 1.0]);
        }
        assert!(mat_vec(&k, &twist).iter().any(|v| v.abs() > 1e-3));
    }

    #[test]
    fn shifted_rectangle_uses_physical_x() {
        let (k, _) = viscous_matrix(0.2, 0.3, 0.25, 1.0, 1.0, 0.3).unwrap();
        assert!(close(k[0][0], 18789.0 / 4375.0, 1e-12));
    }
}
