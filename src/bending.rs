//! Изгибная жёсткость BFS-элемента: `K_bending · u` и её диагональ.
//!
//! **Временный файл-заглушка.** Когда участник 1 передаст свою
//! реализацию, этот модуль заменяется на его, а `operator.rs` остаётся
//! без изменений — сигнатуры согласованы.
//!
//! Математика — guide §10–§11: элементная матрица жёсткости равна
//! `K[r, s] = ∫_e b(N_r)^T Q b(N_s) dΩ`, интеграл считается
//! квадратурой Гаусса 4 × 4. Матрица материала изотропной пластины:
//! 
//! Q = D · [ 1    ν     0       ]
//!         [ ν    1     0       ]
//!         [ 0    0     (1 - ν)/2 ]
//!
//! Множитель `(1 - ν)/2` (а не `1 - ν`) — потому что в векторе
//! `b(N) = (N_xx, N_yy, 2·N_xy)` уже сидит двойка при смешанной
//! производной.

use crate::basis::basis_at;
use crate::errors::{ProjectError, ProjectResult};
use crate::grid::Grid;
use crate::parallel::parallel_accumulate;
use crate::quadrature::{N_GAUSS, W, XI};

/// Матрица материала `Q` для изотропной пластины.
///
/// `D` — изгибная жёсткость, `nu` — коэффициент Пуассона. Возвращает
/// 3 × 3 таблицу, готовую к умножению на `b(N)`. Матрица симметричная.
fn material_matrix(d: f64, nu: f64) -> [[f64; 3]; 3] {
    [
        [d, d * nu, 0.0],
        [d * nu, d, 0.0],
        [0.0, 0.0, d * (1.0 - nu) / 2.0],
    ]
}

/// Прибавить вклад прямоугольника `(i, j)` в `K_bending · u`
/// к локальному буферу `target`.
fn accumulate_element_bending_action(
    grid: &Grid,
    q_mat: &[[f64; 3]; 3],
    u: &[f64],
    i: usize,
    j: usize,
    target: &mut [f64],
) {
    let x_lines = grid.x_lines();
    let y_lines = grid.y_lines();
    let x0 = x_lines[i];
    let y0 = y_lines[j];
    let hx = x_lines[i + 1] - x0;
    let hy = y_lines[j + 1] - y0;
    let area = hx * hy;
    let dofs = grid.element_dofs(i, j).expect("валидные индексы элемента");
    
    let mut u_local = [0.0_f64; 16];
    for k in 0..16 {
        u_local[k] = u[dofs[k]];
    }
    
    let mut v_local = [0.0_f64; 16];
    for a in 0..N_GAUSS {
        let xi = XI[a];
        for b in 0..N_GAUSS {
            let eta = XI[b];
            let basis = basis_at(xi, eta, hx, hy);
            
            let mut bw = [0.0_f64; 3];
            for s in 0..16 {
                let bs = basis.b[s];
                bw[0] += u_local[s] * bs[0];
                bw[1] += u_local[s] * bs[1];
                bw[2] += u_local[s] * bs[2];
            }
            
            let qbw = [
                q_mat[0][0] * bw[0] + q_mat[0][1] * bw[1] + q_mat[0][2] * bw[2],
                q_mat[1][0] * bw[0] + q_mat[1][1] * bw[1] + q_mat[1][2] * bw[2],
                q_mat[2][0] * bw[0] + q_mat[2][1] * bw[1] + q_mat[2][2] * bw[2],
            ];
            let scale = W[a] * W[b] * area;
            for k in 0..16 {
                let br = basis.b[k];
                let contribution = br[0] * qbw[0] + br[1] * qbw[1] + br[2] * qbw[2];
                v_local[k] += scale * contribution;
            }
        }
    }
    for k in 0..16 {
        target[dofs[k]] += v_local[k];
    }
}

/// Прибавить вклад прямоугольника `(i, j)` в диагональ изгиба
/// к локальному буферу `target`.
fn accumulate_element_bending_diagonal(
    grid: &Grid,
    q_mat: &[[f64; 3]; 3],
    i: usize,
    j: usize,
    target: &mut [f64],
) {
    let x_lines = grid.x_lines();
    let y_lines = grid.y_lines();
    let x0 = x_lines[i];
    let y0 = y_lines[j];
    let hx = x_lines[i + 1] - x0;
    let hy = y_lines[j + 1] - y0;
    let area = hx * hy;
    let dofs = grid.element_dofs(i, j).expect("валидные индексы элемента");
    
    let mut diag_local = [0.0_f64; 16];
    for a in 0..N_GAUSS {
        let xi = XI[a];
        for b in 0..N_GAUSS {
            let eta = XI[b];
            let basis = basis_at(xi, eta, hx, hy);
            let scale = W[a] * W[b] * area;
            for r in 0..16 {
                let br = basis.b[r];
                let qbr = [
                q_mat[0][0] * br[0] + q_mat[0][1] * br[1] + q_mat[0][2] * br[2],
                q_mat[1][0] * br[0] + q_mat[1][1] * br[1] + q_mat[1][2] * br[2],
                q_mat[2][0] * br[0] + q_mat[2][1] * br[1] + q_mat[2][2] * br[2],
                ];
                let entry = br[0] * qbr[0] + br[1] * qbr[1] + br[2] * qbr[2];
                diag_local[r] += scale * entry;
            }
        }
    }
    for k in 0..16 {
        target[dofs[k]] += diag_local[k];
    }
}

/// Прибавить к `v` вклад изгибной жёсткости `K_bending · u`.
///
/// Функция прибавляет к `v`, обнуление делает вызывающий (тот же
/// принцип, что у `assemble_load` и `support_action`).
///
/// Возвращает ошибку, если длины `u` и `v` не равны `grid.n_dofs()`.
pub fn bending_action(
    grid: &Grid,
    d: f64,
    nu: f64,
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

    let q = material_matrix(d, nu);

    let mut elements: Vec<(usize, usize)> = Vec::new();
    for i in 0..grid.n_x() {
        for j in 0..grid.n_y() {
            elements.push((i, j));
        }
    }

    let partial = parallel_accumulate(&elements, grid.n_dofs(), |i, j, acc| {
        accumulate_element_bending_action(grid, &q, u, i, j, acc);
    });
    for (x, y) in v.iter_mut().zip(partial.iter()) {
        *x += y;
    }
    Ok(())
}

/// Прибавить к `diag` диагональ изгибной жёсткости.
///
/// Диагональный элемент равен `∫_e b(N_r)^T Q b(N_r) dΩ`.
///
/// Возвращает ошибку, если длина `diag` не равна `grid.n_dofs()`.
pub fn bending_diagonal(
    grid: &Grid,
    d: f64,
    nu: f64,
    diag: &mut [f64],
) -> ProjectResult<()> {
    let expected = grid.n_dofs();
    if diag.len() != expected {
        return Err(ProjectError::InvalidArgs(format!(
            "вектор diag имеет длину {}, ожидалось {expected} (n_dofs)",
            diag.len()
        )));
    }

    let q_mat = material_matrix(d, nu);

    let mut elements: Vec<(usize, usize)> = Vec::new();
    for i in 0..grid.n_x() {
        for j in 0..grid.n_y() {
            elements.push((i, j));
        }
    }

    let partial = parallel_accumulate(&elements, grid.n_dofs(), |i, j, acc| {
        accumulate_element_bending_diagonal(grid, &q_mat, i, j, acc);
    });
    for (x, y) in diag.iter_mut().zip(partial.iter()) {
        *x += y;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{bending_action, bending_diagonal};
    use crate::data::Data;

    /// Изгиб плоского подъёма `w = 1` тождественно нулевой:
    /// кривизны постоянного поля равны нулю, поэтому
    /// `bending_action` ничего не прибавляет.
    #[test]
    fn bending_of_flat_lift_is_zero() {
        let data = Data::stage_one().expect("данные первого опыта");
        let grid = data.grid();

        let mut u = vec![0.0_f64; grid.n_dofs()];
        for idx in (0..u.len()).step_by(4) {
            u[idx] = 1.0;
        }

        let mut v = vec![0.0_f64; grid.n_dofs()];
        bending_action(grid, data.flexural(), data.nu(), &u, &mut v)
            .expect("изгиб плоского поля");

        let max_abs = v.iter().fold(0.0_f64, |acc, x| acc.max(x.abs()));
        assert!(
            max_abs < 1e-12,
            "изгиб плоского подъёма должен быть нулевым, максимум = {max_abs}"
        );
    }

    /// Диагональ изгиба строго положительна на всех DOF:
    /// на плоском подъёме нет вклада только у w-компонент, но диагональ
    /// собирается отдельно и по вторым производным тоже положительна.
    #[test]
    fn bending_diagonal_is_positive() {
        let data = Data::stage_one().expect("данные первого опыта");
        let grid = data.grid();

        let mut diag = vec![0.0_f64; grid.n_dofs()];
        bending_diagonal(grid, data.flexural(), data.nu(), &mut diag)
            .expect("диагональ изгиба");

        for (idx, value) in diag.iter().enumerate() {
            assert!(
                *value > 0.0,
                "диагональ изгиба в {idx} не положительна: {value}"
            );
        }
    }

    /// Симметрия: `u^T (K w) = w^T (K u)`.
    ///
    /// Это ключевое свойство матрицы жёсткости изотропной пластины.
    /// Тест ловит ошибки в сборке, в материальной матрице `Q`
    /// и в порядке базисных функций.
    #[test]
    fn bending_operator_is_symmetric() {
        let data = Data::stage_one().expect("данные первого опыта");
        let grid = data.grid();
        let n = grid.n_dofs();

        // Детерминированные нетривиальные векторы.
        let u: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.37).sin()).collect();
        let w: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.11).cos()).collect();

        let mut ku = vec![0.0_f64; n];
        let mut kw = vec![0.0_f64; n];
        bending_action(grid, data.flexural(), data.nu(), &u, &mut ku)
            .expect("K · u");
        bending_action(grid, data.flexural(), data.nu(), &w, &mut kw)
            .expect("K · w");

        let lhs: f64 = u.iter().zip(kw.iter()).map(|(a, b)| a * b).sum();
        let rhs: f64 = w.iter().zip(ku.iter()).map(|(a, b)| a * b).sum();
        let norm = lhs.abs().max(rhs.abs()).max(1.0);
        assert!(
            (lhs - rhs).abs() / norm < 1e-10,
            "нарушена симметрия: u·(K w) = {lhs}, w·(K u) = {rhs}"
        );
    }

    /// Линейность: `K · (α u + β w) = α K u + β K w`.
    #[test]
    fn bending_operator_is_linear() {
        let data = Data::stage_one().expect("данные первого опыта");
        let grid = data.grid();
        let n = grid.n_dofs();

        let u: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.23).sin()).collect();
        let w: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.19).cos()).collect();
        let alpha = 0.7_f64;
        let beta = -1.3_f64;

        let mut ku = vec![0.0_f64; n];
        let mut kw = vec![0.0_f64; n];
        bending_action(grid, data.flexural(), data.nu(), &u, &mut ku).unwrap();
        bending_action(grid, data.flexural(), data.nu(), &w, &mut kw).unwrap();

        let combo: Vec<f64> = (0..n).map(|i| alpha * u[i] + beta * w[i]).collect();
        let mut kc = vec![0.0_f64; n];
        bending_action(grid, data.flexural(), data.nu(), &combo, &mut kc).unwrap();

        for idx in 0..n {
            let expected = alpha * ku[idx] + beta * kw[idx];
            let diff = (kc[idx] - expected).abs();
            let norm = expected.abs().max(1.0);
            assert!(
                diff / norm < 1e-12,
                "{idx}: K(αu+βw) = {}, αKu+βKw = {expected}",
                kc[idx]
            );
        }
    }

    /// Неверные длины отвергаются.
    #[test]
    fn wrong_vector_lengths_are_rejected() {
        let data = Data::stage_one().expect("данные первого опыта");
        let grid = data.grid();
        let u_ok = vec![0.0_f64; grid.n_dofs()];
        let u_short = vec![0.0_f64; 10];
        let mut v_ok = vec![0.0_f64; grid.n_dofs()];
        let mut v_short = vec![0.0_f64; 10];
        let mut diag_short = vec![0.0_f64; 10];

        assert!(bending_action(grid, 1.0, 0.3, &u_short, &mut v_ok).is_err());
        assert!(bending_action(grid, 1.0, 0.3, &u_ok, &mut v_short).is_err());
        assert!(bending_diagonal(grid, 1.0, 0.3, &mut diag_short).is_err());
    }
}
