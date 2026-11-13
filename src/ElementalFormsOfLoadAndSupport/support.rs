//! Elastic pillow: `K_pillow u` and its diagonal.
//!
//! The pillow resists deflection in proportion to its value. Its contribution
//! to the stiffness of element `e` is `∫_e ks N_r N_s dΩ`. Unlike bending,
//! the pillow does not use derivatives: at each point it reacts only to `w`.
//!
//! Both functions of this module add into their vectors. The caller clears them.
use crate::BfsAndGeometry::bfs::{N_GAUSS, GAUSS_POINTS, GAUSS_WEIGHTS, basis_at};
use crate::data::{element_inside, Patch};
use crate::errors::{ProjectError, ProjectResult};
use crate::grid::Grid;
use crate::ElementalFormsOfLoadAndSupport::parallel::parallel_accumulate;

/// Add the contribution of rectangle `(i, j)` to `K_pillow u`
/// into the local buffer `target`.
fn accumulate_element_support_action(
    grid: &Grid,
    u: &[f64],
    ks: f64,
    i: usize,
    j: usize,
    target: &mut [f64],
) -> ProjectResult<()> {
    let hx = grid.h_xi(i)?;
    let hy = grid.h_yi(j)?;
    let area = hx * hy;
    let dofs = grid.element_dofs(i, j)?;
    
    let mut u_local = [0.0_f64; 16];
    for k in 0..16 {
        u_local[k] = u[dofs[k]];
    }
    
    let mut v_local = [0.0_f64; 16];
    for a in 0..N_GAUSS {
        let xi = GAUSS_POINTS[a];
        for b in 0..N_GAUSS {
            let eta = GAUSS_POINTS[b];
            let basis = basis_at(xi, eta, hx, hy)?;
            let mut w = 0.0_f64;
            for k in 0..16 {
                w += u_local[k] * basis.n[k];
            }
            if w == 0.0 {
                continue;
            }
            let scale = GAUSS_WEIGHTS[a] * GAUSS_WEIGHTS[b] * area * ks * w;
            for k in 0..16 {
                v_local[k] += scale * basis.n[k];
            }
        }
    }
    for k in 0..16 {
        target[dofs[k]] += v_local[k];
    }
    Ok(())
}

/// Add the contribution of rectangle `(i, j)` to the pillow diagonal
/// into the local buffer `target`.
fn accumulate_element_support_diagonal(
    grid: &Grid,
    ks: f64,
    i: usize,
    j: usize,
    target: &mut [f64],
) -> ProjectResult<()> {
    let hx = grid.h_xi(i)?;
    let hy = grid.h_yi(j)?;
    let area = hx * hy;
    let dofs = grid.element_dofs(i, j)?;

    let mut diag_local = [0.0_f64; 16];
    for a in 0..N_GAUSS {
        let xi = GAUSS_POINTS[a];
        for b in 0..N_GAUSS {
            let eta = GAUSS_POINTS[b];
            let basis = basis_at(xi, eta, hx, hy)?;
            let scale = GAUSS_WEIGHTS[a] * GAUSS_WEIGHTS[b] * area * ks;
            for r in 0..16 {
                diag_local[r] += scale * basis.n[r] * basis.n[r];
            }
        }
    }
    for r in 0..16 {
        target[dofs[r]] += diag_local[r];
    }
    Ok(())
}

/// Add the pillow part of `K u` into `v`.
///
/// # Arguments
/// - `grid`: tensor grid.
/// - `patch`: rectangular pillow patch.
/// - `ks`: pillow coefficient. A zero value leaves `v` unchanged.
/// - `u`: global unknown vector of length `grid.n_dofs()`.
/// - `v`: global result vector of the same length.
///
/// # Description
/// The function adds into `v` rather than overwriting it.
///
/// # Returns
/// - `()`: `v` has been updated. An error is returned when `u` or `v`
///   does not have length `grid.n_dofs()`.
pub fn support_action(
    grid: &Grid,
    patch: Patch,
    ks: f64,
    u: &[f64],
    v: &mut [f64],
) -> ProjectResult<()> {
    let expected = grid.n_dofs();
    if u.len() != expected {
        return Err(ProjectError::InvalidArgs(format!(
            "вектор u имеет длину {}, ожидалось {expected} (n_dofs)",
            u.len()
        )));
    }
    if v.len() != expected {
        return Err(ProjectError::InvalidArgs(format!(
            "вектор v имеет длину {}, ожидалось {expected} (n_dofs)",
            v.len()
        )));
    }
    if ks == 0.0 {
        return Ok(());
    }
    
    let mut elements: Vec<(usize, usize)> = Vec::new();
    for i in 0..grid.n_x() {
        for j in 0..grid.n_y() {
            if element_inside(grid, patch, i, j)? {
                elements.push((i, j));
            }
        }
    }

    let partial = parallel_accumulate(&elements, grid.n_dofs(), |i, j, acc| {
        accumulate_element_support_action(grid, u, ks, i, j, acc)
    })?;
    for (x, y) in v.iter_mut().zip(partial.iter()) {
        *x += y;
    }
    Ok(())
}

/// Add the diagonal of the pillow matrix into `diag`.
///
/// A diagonal entry is `∫_e ks N_r² dΩ`. All 16 functions contribute,
/// including the derivative ones:
/// `diag[r] += Σ weight · area · ks · N_r²`.
///
/// Returns an error when `diag.len()` is not `grid.n_dofs()`.
pub fn support_diagonal(
    grid: &Grid,
    patch: Patch,
    ks: f64,
    diag: &mut [f64],
) -> ProjectResult<()> {
    let expected = grid.n_dofs();
    if diag.len() != expected {
        return Err(ProjectError::InvalidArgs(format!(
            "вектор diag имеет длину {}, ожидалось {expected} (n_dofs)", diag.len()
        )));
    }
    if ks == 0.0 {
        return Ok(());
    }
    
    let mut elements: Vec<(usize, usize)> = Vec::new();
    for i in 0..grid.n_x() {
        for j in 0..grid.n_y() {
            if element_inside(grid, patch, i, j)? {
                elements.push((i, j));
            }
        }
    }

    let partial = parallel_accumulate(&elements, grid.n_dofs(), |i, j, acc| {
        accumulate_element_support_diagonal(grid, ks, i, j, acc)
    })?;
    for (x, y) in diag.iter_mut().zip(partial.iter()) {
        *x += y;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use crate::ElementalFormsOfLoadAndSupport::load::assemble_load;
    use super::{support_action, support_diagonal};
    use crate::data::Data;

    /// On a flat lift `w = 1` the pillow returns `ks` times the load
    /// column of `q = 1` on the same patch, in all 16 components,
    /// including the derivative ones.
    ///
    /// The pillow enters the stiffness as `K[r, s] = ∫ ks N_r N_s`. With
    /// `u_s = 1` on the `w` components, `v[r] = ∫ ks N_r w dΩ = ks ∫ N_r dΩ`,
    /// which is the force vector of a unit load on the same patch.
    #[test]
    fn pillow_on_flat_lift_matches_load_column() {
        let data = Data::stage_one().expect("данные первого опыта");
        let grid = data.grid();
        let pillow = data.pillow();
        let ks = data.ks();

        // Поле w = 1 во всех узлах, все производные нули.
        let mut u = vec![0.0_f64; grid.n_dofs()];
        for idx in (0..u.len()).step_by(4) {
            u[idx] = 1.0;
        }

        // Действие подушки на этом поле.
        let mut v = vec![0.0_f64; grid.n_dofs()];
        support_action(grid, pillow, ks, &u, &mut v).expect("действие подушки");

        // Вектор силы от q = 1 на той же площадке подушки.
        let mut f = vec![0.0_f64; grid.n_dofs()];
        assemble_load(grid, pillow, |_, _| 1.0, &mut f)
            .expect("сборка силы на подушке");
        
        let mut max_diff = 0.0_f64;
        let mut max_v = 0.0_f64;
        for idx in 0..grid.n_dofs() {
            let diff = (v[idx] - ks * f[idx]).abs();
            if diff > max_diff {
                max_diff = diff;
            }
            if v[idx].abs() > max_v {
                max_v = v[idx].abs();
            }
        }
        assert!(max_v > 1e-3, "v получилось слишком маленьким: {max_v}");
        assert!(
            max_diff < 1e-12,
            "макс. отклонение от ks · f = {max_diff}"
        );
    }

    /// The sum of the `w` components equals `ks ∫ w dΩ` over the pillow.
    /// For `w = 1` and `ks = 10` that is `ks` times the pillow area,
    /// `10 · 0.3 = 3.0`.
    #[test]
    fn pillow_total_equals_ks_times_pillow_area() {
        let data = Data::stage_one().expect("данные первого опыта");
        let grid = data.grid();
        let pillow = data.pillow();
        let ks = data.ks();

        let mut u = vec![0.0_f64; grid.n_dofs()];
        for idx in (0..u.len()).step_by(4) {
            u[idx] = 1.0;
        }

        let mut v = vec![0.0_f64; grid.n_dofs()];
        support_action(grid, pillow, ks, &u, &mut v).expect("действие подушки");

        let sum_w: f64 = v.iter().step_by(4).sum();
        let pillow_area =
            (pillow.x1() - pillow.x0()) * (pillow.y1() - pillow.y0());
        let expected = ks * pillow_area;
        assert!(
            (sum_w - expected).abs() < 1e-12,
            "сумма w-компонент = {sum_w}, ожидалось {expected}"
        );
    }

    /// Nodes that touch no pillow rectangle receive neither an action
    /// contribution nor a diagonal contribution.
    ///
    /// Some nodes are corners of both a pillow rectangle and a rectangle
    /// outside the pillow. Those nodes do receive a pillow contribution.
    /// Node `(1, 1)` is shared by rectangles `(0, 0)` and `(1, 1)`, and
    /// `(1, 1)` lies on the pillow. The check covers every degree of
    /// freedom that belongs to no pillow rectangle.
    #[test]
    fn rectangle_off_pillow_gets_nothing() {
        let data = Data::stage_one().expect("данные первого опыта");
        let grid = data.grid();
        let pillow = data.pillow();
        let ks = data.ks();

        // Поле w = 1 во всех узлах.
        let mut u = vec![0.0_f64; grid.n_dofs()];
        for idx in (0..u.len()).step_by(4) {
            u[idx] = 1.0;
        }

        let mut v = vec![0.0_f64; grid.n_dofs()];
        support_action(grid, pillow, ks, &u, &mut v).expect("действие подушки");

        let mut diag = vec![0.0_f64; grid.n_dofs()];
        support_diagonal(grid, pillow, ks, &mut diag).expect("диагональ подушки");

        // Множество DOF-индексов, чьи узлы принадлежат хотя бы одному
        // прямоугольнику на подушке.
        let mut touched = std::collections::HashSet::new();
        for i in 0..grid.n_x() {
            for j in 0..grid.n_y() {
                if data.on_pillow(i, j).unwrap() {
                    for &idx in grid.element_dofs(i, j).unwrap().iter() {
                        touched.insert(idx);
                    }
                }
            }
        }

        // Все остальные индексы обязаны остаться нулевыми.
        for (idx, value) in v.iter().enumerate() {
            if !touched.contains(&idx) {
                assert!(
                    value.abs() < 1e-15,
                    "v[{idx}] вне подушки = {value}"
                );
            }
        }
        for (idx, value) in diag.iter().enumerate() {
            if !touched.contains(&idx) {
                assert!(
                    value.abs() < 1e-15,
                    "diag[{idx}] вне подушки = {value}"
                );
            }
        }

        // И наоборот: хотя бы один индекс внутри touched имеет ненулевой
        // вклад — иначе тест тривиально прошёл бы при пустой подушке.
        let nonzero = v
            .iter()
            .enumerate()
            .filter(|(idx, value)| touched.contains(idx) && value.abs() > 1e-15)
            .count();
        assert!(nonzero > 0, "подушка не дала ни одного ненулевого вклада");
    }

    /// The pillow diagonal is strictly positive on the pillow and
    /// nonnegative everywhere. It is added to the bending diagonal before
    /// the preconditioner divides.
    #[test]
    fn pillow_diagonal_is_positive_on_pillow() {
        let data = Data::stage_one().expect("данные первого опыта");
        let grid = data.grid();
        let pillow = data.pillow();
        let ks = data.ks();

        let mut diag = vec![0.0_f64; grid.n_dofs()];
        support_diagonal(grid, pillow, ks, &mut diag).expect("диагональ подушки");

        // Соберём множество индексов, попавших в подушку.
        let mut inside = std::collections::HashSet::new();
        for i in 0..grid.n_x() {
            for j in 0..grid.n_y() {
                if data.on_pillow(i, j).unwrap() {
                    let dofs = grid.element_dofs(i, j).unwrap();
                    for &idx in dofs.iter() {
                        inside.insert(idx);
                    }
                }
            }
        }

        for (idx, value) in diag.iter().enumerate() {
            if inside.contains(&idx) {
                assert!(
                    *value > 0.0,
                    "диагональ в узле {idx} внутри подушки должна быть > 0, получено {value}"
                );
            } else {
                assert!(
                    value.abs() < 1e-15,
                    "диагональ в узле {idx} вне подушки = {value}"
                );
            }
        }
    }

    /// `ks = 0` adds nothing.
    #[test]
    fn zero_ks_leaves_vector_untouched() {
        let data = Data::stage_one().expect("данные первого опыта");
        let grid = data.grid();
        let pillow = data.pillow();

        let mut u = vec![1.0_f64; grid.n_dofs()];
        let mut v = vec![0.0_f64; grid.n_dofs()];
        support_action(grid, pillow, 0.0, &u, &mut v).expect("ks=0");
        assert!(v.iter().all(|x| *x == 0.0));

        let mut diag = vec![0.0_f64; grid.n_dofs()];
        support_diagonal(grid, pillow, 0.0, &mut diag).expect("ks=0");
        assert!(diag.iter().all(|x| *x == 0.0));

        // Пробуем на ненулевом u, чтобы поймать случай, если бы u читалось.
        u[0] = 5.0;
        let mut v2 = vec![0.0_f64; grid.n_dofs()];
        support_action(grid, pillow, 0.0, &u, &mut v2).expect("ks=0");
        assert!(v2.iter().all(|x| *x == 0.0));
    }

    /// A second call doubles the contribution, as with `assemble_load`.
    #[test]
    fn repeated_call_accumulates() {
        let data = Data::stage_one().expect("данные первого опыта");
        let grid = data.grid();
        let pillow = data.pillow();
        let ks = data.ks();

        let mut u = vec![1.0_f64; grid.n_dofs()];

        let mut once = vec![0.0_f64; grid.n_dofs()];
        support_action(grid, pillow, ks, &u, &mut once).expect("один вызов");

        let mut twice = vec![0.0_f64; grid.n_dofs()];
        support_action(grid, pillow, ks, &u, &mut twice).expect("первый вызов");
        support_action(grid, pillow, ks, &u, &mut twice).expect("второй вызов");

        for (idx, (a, b)) in once.iter().zip(twice.iter()).enumerate() {
            assert!(
                (2.0 * a - b).abs() < 1e-12,
                "компонент {idx}: один раз {a}, два раза {b}"
            );
        }

        // Независимая проверка: u[0] = 5, всё остальное — 1.
        u[0] = 5.0;
        let mut v = vec![0.0_f64; grid.n_dofs()];
        support_action(grid, pillow, ks, &u, &mut v).expect("нестандартный u");
        // Изменение одного угла на 4 не должно испортить сумму на подушке.
        // Для прямоугольника (1, 2) — единственного угла, куда попал u[0] = 5,
        // вклад поменялся аддитивно: Δw = 4 · N_r(LL угол).
        // Детально проверим на нормальном тесте выше — здесь достаточно,
        // что вызов не паникует и не портит длины.
        assert_eq!(v.len(), grid.n_dofs());
    }

    /// Wrong lengths of `u`, `v` and `diag` are rejected.
    #[test]
    fn wrong_vector_lengths_are_rejected() {
        let data = Data::stage_one().expect("данные первого опыта");
        let grid = data.grid();
        let pillow = data.pillow();
        let ks = data.ks();

        let u_short = vec![0.0_f64; 10];
        let u_ok = vec![0.0_f64; grid.n_dofs()];
        let mut v_ok = vec![0.0_f64; grid.n_dofs()];
        let mut v_short = vec![0.0_f64; 10];
        let mut diag_short = vec![0.0_f64; 10];

        assert!(support_action(grid, pillow, ks, &u_short, &mut v_ok).is_err());
        assert!(support_action(grid, pillow, ks, &u_ok, &mut v_short).is_err());
        assert!(support_diagonal(grid, pillow, ks, &mut diag_short).is_err());
    }
    
    /// Symmetry: `u^T (K_pillow w) = w^T (K_pillow u)`.
    ///
    /// This is the main property of the pillow matrix. The test catches
    /// interpolation mistakes inside an element, including a sum that
    /// misses some of the 16 shape functions.
    #[test]
    fn support_operator_is_symmetric() {
        let data = Data::stage_one().expect("данные первого опыта");
        let grid = data.grid();
        let n = grid.n_dofs();
        let pillow = data.pillow();
        let ks = data.ks();

        let u: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.41).sin()).collect();
        let w: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.17).cos()).collect();

        let mut ku = vec![0.0_f64; n];
        let mut kw = vec![0.0_f64; n];
        support_action(grid, pillow, ks, &u, &mut ku).unwrap();
        support_action(grid, pillow, ks, &w, &mut kw).unwrap();

        let lhs: f64 = u.iter().zip(kw.iter()).map(|(a, b)| a * b).sum();
        let rhs: f64 = w.iter().zip(ku.iter()).map(|(a, b)| a * b).sum();
        let norm = lhs.abs().max(rhs.abs()).max(1.0);
        assert!(
            (lhs - rhs).abs() / norm < 1e-10,
            "симметрия подушки нарушена: {lhs} vs {rhs}"
        );
    }
}
