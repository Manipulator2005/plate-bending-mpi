use crate::bfs::{Basis, GAUSS_POINTS, GAUSS_WEIGHTS};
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
    let material_q = material(flexural, nu);
    let mut stiffness = [[0.0; 16]; 16];
    // Внешние два цикла — 4×4 точки Гаусса по ξ и η.
    for (&xi, &weight_xi) in GAUSS_POINTS.iter().zip(&GAUSS_WEIGHTS) {
        for (&eta, &weight_eta) in GAUSS_POINTS.iter().zip(&GAUSS_WEIGHTS) {
            let basis = Basis::basis_at(xi, eta, hx, hy)?;
            // hx*hy переводит интеграл с единичного квадрата на прямоугольник.
            let gauss_weight = weight_xi * weight_eta * hx * hy;
            // Столбец column: кривизна функции N_column один раз умножается на Q.
            for (column, curvature_s) in basis.b.iter().enumerate() {
                let q_curvature_s = mul3(&material_q, curvature_s);
                // Строки только до column: матрица симметрична.
                for (row, curvature_r) in basis.b.iter().enumerate().take(column + 1) {
                    let contribution = gauss_weight * dot3(curvature_r, &q_curvature_s);
                    stiffness[row][column] += contribution;
                    if row != column {
                        stiffness[column][row] += contribution;
                    }
                }
            }
        }
    }
    let diagonal = std::array::from_fn(|row| stiffness[row][row]);
    Ok((stiffness, diagonal))
}

/// K_e u_e одного прямоугольника, посчитанное в точках Гаусса без матрицы
pub fn element_bending_action(
    hx: f64,
    hy: f64,
    flexural: f64,
    nu: f64,
    u: &[f64; 16],
) -> ProjectResult<[f64; 16]> {
    let material_q = material(flexural, nu);
    let mut local_force = [0.0; 16];
    // Те же 4×4 точки Гаусса, что и при сборке матрицы.
    for (&xi, &weight_xi) in GAUSS_POINTS.iter().zip(&GAUSS_WEIGHTS) {
        for (&eta, &weight_eta) in GAUSS_POINTS.iter().zip(&GAUSS_WEIGHTS) {
            let basis = Basis::basis_at(xi, eta, hx, hy)?;
            // Кривизна поля κ = Σ coefficient_s · b(N_s), три компоненты.
            let mut field_curvature = [0.0; 3];
            for (coefficient, curvature_s) in u.iter().zip(&basis.b) {
                for component in 0..3 {
                    field_curvature[component] += coefficient * curvature_s[component];
                }
            }
            let q_field_curvature = mul3(&material_q, &field_curvature);
            let gauss_weight = weight_xi * weight_eta * hx * hy;
            // Вклад точки в локальную «силу» каждой из 16 функций.
            for (force, curvature_r) in local_force.iter_mut().zip(&basis.b) {
                *force += gauss_weight * dot3(curvature_r, &q_field_curvature);
            }
        }
    }
    Ok(local_force)
}

/// Прибавляет к `out` локальные векторы всех прямоугольников.
///
/// Прямоугольники делятся на `nchunks` кусков. Каждый кусок пишет только
/// в свой буфер, затем буферы складываются, поэтому два потока не пишут
/// в одну ячейку. `out` не обнуляется.
pub fn assemble_elements<F>(
    grid: &Grid,
    nchunks: usize,
    out: &mut [f64],
    local: F,
) -> ProjectResult<()>
where
    F: Fn(usize, usize, &[usize; 16]) -> ProjectResult<[f64; 16]> + Sync,
{
    let n = grid.n_dofs();
    if out.len() != n {
        return Err(ProjectError::DimensionMismatch(format!(
            "assembly expects a vector of length {n}, got {}",
            out.len()
        )));
    }
    if nchunks == 0 {
        return Err(ProjectError::InvalidArgs(
            "number of chunks must be positive".into(),
        ));
    }
    let n_x = grid.n_x();
    let n_elem = n_x * grid.n_y();
    let buffers = (0..nchunks)
        .into_par_iter()
        .map(|c| {
            let mut buf = vec![0.0; n];
            for e in chunk_idx(c, n_elem, nchunks) {
                let (i, j) = (e % n_x, e / n_x);
                let dofs = grid.element_dofs(i, j)?;
                let values = local(i, j, &dofs)?;
                for (&g, v) in dofs.iter().zip(values) {
                    buf[g] += v;
                }
            }
            Ok(buf)
        })
        .collect::<ProjectResult<Vec<Vec<f64>>>>()?;
    out.par_iter_mut().enumerate().for_each(|(g, o)| {
        *o += buffers.iter().map(|buf| buf[g]).sum::<f64>();
    });
    Ok(())
}

/// Прибавляет изгибное произведение Ku всей пластины к `v`.
/// Вектор `v` не обнуляется. Сила, подушка и закрепления сюда не входят.
pub fn bending_action(
    grid: &Grid,
    flexural: f64,
    nu: f64,
    u: &[f64],
    v: &mut [f64],
    nthreads: usize,
) -> ProjectResult<()> {
    check_material(flexural, nu)?;
    if u.len() != grid.n_dofs() {
        return Err(ProjectError::DimensionMismatch(format!(
            "bending action expects u of length {}, got {}",
            grid.n_dofs(),
            u.len()
        )));
    }
    assemble_elements(grid, nthreads, v, |i, j, dofs| {
        let local = std::array::from_fn(|r| u[dofs[r]]);
        element_bending_action(grid.h_xi(i)?, grid.h_yi(j)?, flexural, nu, &local)
    })
}

/// Прибавляет диагональ изгибной жёсткости всей пластины к `diag`.
/// Вектор `diag` не обнуляется.
pub fn bending_diagonal(
    grid: &Grid,
    flexural: f64,
    nu: f64,
    diag: &mut [f64],
    nthreads: usize,
) -> ProjectResult<()> {
    assemble_elements(grid, nthreads, diag, |i, j, _| {
        Ok(bending_matrix(grid.h_xi(i)?, grid.h_yi(j)?, flexural, nu)?.1)
    })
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
        let basis = Basis::basis_at(xi, xi, 1.0, 1.0).unwrap();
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

    #[test]
    fn global_action_equals_assembled_local_matrices() {
        let grid = stage_one();
        let u = test_vector(grid.n_dofs());
        let mut v = vec![0.0; grid.n_dofs()];
        bending_action(&grid, 1.0, 0.3, &u, &mut v, 3).unwrap();
        let mut expected = vec![0.0; grid.n_dofs()];
        for j in 0..grid.n_y() {
            for i in 0..grid.n_x() {
                let dofs = grid.element_dofs(i, j).unwrap();
                let (k, _) =
                    bending_matrix(grid.h_xi(i).unwrap(), grid.h_yi(j).unwrap(), 1.0, 0.3).unwrap();
                let local = mat_vec(&k, &std::array::from_fn(|r| u[dofs[r]]));
                for (&g, val) in dofs.iter().zip(local) {
                    expected[g] += val;
                }
            }
        }
        for (a, b) in v.iter().zip(&expected) {
            assert!(close(*a, *b, 1e-12));
        }
    }

    #[test]
    fn global_plane_field_gives_zero() {
        let grid = stage_one();
        let mut u = vec![0.0; grid.n_dofs()];
        for (j, &y) in grid.y_lines().iter().enumerate() {
            for (i, &x) in grid.x_lines().iter().enumerate() {
                let dofs = grid.node_dofs(i, j).unwrap();
                u[dofs[0]] = 1.0 + 2.0 * x - 3.0 * y;
                u[dofs[1]] = 2.0;
                u[dofs[2]] = -3.0;
            }
        }
        let mut v = vec![0.0; grid.n_dofs()];
        bending_action(&grid, 1.0, 0.3, &u, &mut v, 4).unwrap();
        assert!(v.iter().all(|value| value.abs() <= 1e-10));
    }

    #[test]
    fn one_and_many_threads_agree() {
        let grid = stage_one();
        let u = test_vector(grid.n_dofs());
        let run = |nthreads: usize| {
            let mut v = vec![0.0; grid.n_dofs()];
            let mut d = vec![0.0; grid.n_dofs()];
            bending_action(&grid, 1.0, 0.3, &u, &mut v, nthreads).unwrap();
            bending_diagonal(&grid, 1.0, 0.3, &mut d, nthreads).unwrap();
            (v, d)
        };
        let (v1, d1) = run(1);
        let norm = |x: &[f64]| x.iter().map(|a| a * a).sum::<f64>().sqrt();
        for nthreads in [2, 3, 4, 8, 64] {
            let (vn, dn) = run(nthreads);
            let dv: Vec<f64> = v1.iter().zip(&vn).map(|(a, b)| a - b).collect();
            let dd: Vec<f64> = d1.iter().zip(&dn).map(|(a, b)| a - b).collect();
            assert!(norm(&dv) <= 1e-7 * norm(&v1).max(1.0));
            assert!(norm(&dd) <= 1e-7 * norm(&d1).max(1.0));
        }
        assert!(d1.iter().all(|value| *value > 0.0));
    }
    #[test]
    fn action_adds_to_v_and_checks_lengths() {
        let grid = stage_one();
        let u = vec![0.0; grid.n_dofs()];
        let mut v = vec![1.0; grid.n_dofs()];
        bending_action(&grid, 1.0, 0.3, &u, &mut v, 2).unwrap();
        assert!(v.iter().all(|value| *value == 1.0));
        assert!(bending_action(&grid, 1.0, 0.3, &u[1..], &mut v, 2).is_err());
        assert!(bending_action(&grid, 1.0, 0.3, &u, &mut v[1..], 2).is_err());
        assert!(bending_action(&grid, -1.0, 0.3, &u, &mut v, 2).is_err());
        assert!(bending_action(&grid, 1.0, 0.3, &u, &mut v, 0).is_err());
    }
}
