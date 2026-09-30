use crate::bfs::{GAUSS_POINTS, GAUSS_WEIGHTS, basis_at};
use crate::errors::ProjectError;
use crate::errors::ProjectResult;
use crate::grid::Grid;

/// Локальная матрица 16×16 одного прямоугольника
pub type LocalMatrix = [[f64; 16]; 16];

/// Матрица материала Q, действующая на (w_xx, w_yy, 2w_xy)
pub fn material(flexural: f64, nu: f64) -> [[f64; 3]; 3] {
    [
        [flexural, flexural * nu, 0.0],
        [flexural * nu, flexural, 0.0],
        [0.0, 0.0, flexural * (1.0 - nu) / 2.0],
    ]
}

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

#[cfg(test)]
mod tests {
    use super::*;

    fn close(got: f64, want: f64, tol: f64) -> bool {
        (got - want).abs() / want.abs().max(1.0) <= tol
    }

    fn stage_one() -> Grid {
        Grid::new(&[0.0, 0.2, 0.5, 0.8, 1.0], &[0.0, 0.25, 0.5, 0.75, 1.0]).unwrap()
    }

    fn mat_vec(k: &LocalMatrix, u: &[f64; 16]) -> [f64; 16] {
        std::array::from_fn(|r| (0..16).map(|s| k[r][s] * u[s]).sum())
    }

    #[test]
    fn one_gauss_point_matches_the_guide() {
        let xi = GAUSS_POINTS[0];
        let basis = basis_at(xi, xi, 1.0, 1.0).unwrap();
        let [nxx, nyy, nxy2] = basis.b[0];
        assert!(close(nxx, -5.09555240775, 1e-10));
        assert!(close(nyy, -5.09555240775, 1e-10));
        assert!(close(nxy2 / 2.0, 0.15028522163, 1e-10));
        let integrand = dot3(&basis.b[0], &mul3(&material(1.0, 0.3), &basis.b[0]));
        assert!(close(integrand, 67.53972119, 1e-9));
        let contribution = GAUSS_WEIGHTS[0] * GAUSS_WEIGHTS[0] * integrand;
        assert!(close(contribution, 2.04312711, 1e-8));
    }
}