use crate::bfs::{GAUSS_POINTS, GAUSS_WEIGHTS, basis_at};
use crate::errors::ProjectError;
use crate::errors::ProjectResult;
use crate::grid::Grid;
use crate::reduction::chunk_idx;
use rayon::prelude::*;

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

/// Изгибная жёсткость одного прямоугольника и её диагональ
pub fn bending_matrix(
    hx: f64,
    hy: f64,
    flexural: f64,
    nu: f64,
) -> ProjectResult<(LocalMatrix, [f64; 16])> {
    check_material(flexural, nu)?;
    let q = material(flexural, nu);
    let mut k = [[0.0; 16]; 16];
    for (&xi, &wa) in GAUSS_POINTS.iter().zip(&GAUSS_WEIGHTS) {
        for (&eta, &wb) in GAUSS_POINTS.iter().zip(&GAUSS_WEIGHTS) {
            let basis = basis_at(xi, eta, hx, hy)?;
            let weight = wa * wb * hx * hy;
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

pub fn element_bending_action(
    hx: f64,
    hy: f64,
    flexural: f64,
    nu: f64,
    u: &[f64; 16],
) -> ProjectResult<[f64; 16]> {
    let q = material(flexural, nu);
    let mut out = [0.0; 16];
    for (&xi, &wa) in GAUSS_POINTS.iter().zip(&GAUSS_WEIGHTS) {
        for (&eta, &wb) in GAUSS_POINTS.iter().zip(&GAUSS_WEIGHTS) {
            let basis = basis_at(xi, eta, hx, hy)?;
            let mut curvature = [0.0; 3];
            for (us, bs) in u.iter().zip(&basis.b) {
                for c in 0..3 {
                    curvature[c] += us * bs[c];
                }
            }
            let moment = mul3(&q, &curvature);
            let weight = wa * wb * hx * hy;
            for (o, br) in out.iter_mut().zip(&basis.b) {
                *o += weight * dot3(br, &moment);
            }
        }
    }
    Ok(out)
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

    #[test]
    fn unit_square_cells_match_exact_fractions() {
        let (k, diag) = bending_matrix(1.0, 1.0, 1.0, 0.3).unwrap();
        assert!(close(k[0][0], 2064.0 / 175.0, 1e-12));
        assert!(close(k[0][4], -1014.0 / 175.0, 1e-12));
        assert!(close(k[0][1], 121.0 / 35.0, 1e-12));
        for r in 0..16 {
            assert_eq!(diag[r], k[r][r]);
            for (s, row) in k.iter().enumerate() {
                assert_eq!(k[r][s], row[r]);
            }
        }
    }

    #[test]
    fn rigid_motions_do_not_bend_the_plate() {
        let (k, _) = bending_matrix(1.0, 1.0, 1.0, 0.3).unwrap();
        let fields: [fn(f64, f64) -> [f64; 4]; 3] = [
            |_, _| [1.0, 0.0, 0.0, 0.0],
            |x, _| [x, 1.0, 0.0, 0.0],
            |_, y| [y, 0.0, 1.0, 0.0],
        ];
        for f in fields {
            let mut u = [0.0; 16];
            for (c, (a, b)) in crate::bfs::CORNERS.into_iter().enumerate() {
                u[4 * c..4 * c + 4].copy_from_slice(&f(a as f64, b as f64));
            }
            assert!(mat_vec(&k, &u).iter().all(|v| v.abs() <= 1e-12));
        }
        let mut twist = [0.0; 16];
        for (c, (a, b)) in crate::bfs::CORNERS.into_iter().enumerate() {
            let (x, y) = (a as f64, b as f64);
            twist[4 * c..4 * c + 4].copy_from_slice(&[x * y, y, x, 1.0]);
        }
        assert!(mat_vec(&k, &twist).iter().any(|v| v.abs() > 1e-3));
    }

    #[test]
    fn stored_matrix_and_gauss_action_agree() {
        let (hx, hy) = (0.3, 0.25);
        let (k, _) = bending_matrix(hx, hy, 1.0, 0.3).unwrap();
        let u: [f64; 16] = std::array::from_fn(|r| ((r * 7 + 3) % 11) as f64 - 5.0);
        let stored = mat_vec(&k, &u);
        let on_the_fly = element_bending_action(hx, hy, 1.0, 0.3, &u).unwrap();
        for (a, b) in stored.iter().zip(on_the_fly) {
            assert!(close(*a, b, 1e-12));
        }
    }

    fn test_vector(n: usize) -> Vec<f64> {
        (0..n)
            .map(|k| ((k * 37 + 11) % 23) as f64 / 7.0 - 1.5)
            .collect()
    }
}