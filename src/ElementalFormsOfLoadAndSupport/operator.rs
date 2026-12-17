//! Полная жёсткость `K = K_bending + K_pillow`: действие и диагональ.
//!
//! Объединяет изгиб (`crate::BfsAndGeometry::bending`) и подушку
//! (`crate::ElementalFormsOfLoadAndSupport::support`) в одной операции `apply_k`.
//! Также собирает полную диагональ для предобусловливателя.
//!
//! `bending_action` и `support_action` только прибавляют к своим векторам.
//! `apply_k` и `apply_k_diagonal` обнуляют выходной вектор перед сборкой.

use crate::BfsAndGeometry::bending::{bending_action, bending_diagonal};
use crate::ElementalFormsOfLoadAndSupport::support::{support_action, support_diagonal};
use crate::data::{Bending, Data, Patch};
use crate::errors::{ProjectError, ProjectResult};
use crate::grid::Grid;

/// Параметры полной жёсткости: изгиб `(D, ν)` и подушка.
// Структура заводилась, чтобы удобнее передавать аргументы в функции.
#[derive(Clone, Copy, Debug)]
pub struct Stiffness {
    pub bending: Bending,
    pub ks: f64,
    pub pillow: Patch,
}

impl Stiffness {
    /// Взять `D`, `ν`, `k_s` и площадку подушки из постановки.
    pub fn from_data(data: &Data) -> Self {
        Self {
            bending: data.bending(),
            ks: data.ks(),
            pillow: data.pillow(),
        }
    }
}

/// apply_k(grid, stiffness, u, v, nthreads) -> Result<(), ProjectError>
///
/// Применить полную жёсткость `K = K_bending + K_pillow` к `u`.
///
/// # Arguments
/// - `grid`: тензорная сетка.
/// - `stiffness`: `D`, `ν` и подушка. Нулевой `ks` отключает подушку.
/// - `u`: глобальный прогиб длины `grid.n_dofs()`.
/// - `v`: глобальная сила той же длины. Перезаписывается.
/// - `nthreads`: число кусков Rayon. Не меньше 1.
///
/// # Description
/// `v` обнуляется и затем получает произведение изгиба и произведение
/// подушки. Оба произведения обходят каждый прямоугольник всей сетки.
/// Это оператор статического решения до исключения шарнира.
///
/// # Returns
/// - `()`: в `v` лежит `K u`. Ошибка возвращается, если длина вектора
///   не совпадает с сеткой.
///
/// # Example
/// ```
/// use plate_bending::ElementalFormsOfLoadAndSupport::operator::{Stiffness, apply_k};
/// use plate_bending::data::Data;
///
/// let data = Data::stage_one().unwrap();
/// let n = data.grid().n_dofs();
/// let u = vec![0.0; n];
/// let mut v = vec![1.0; n];
/// apply_k(data.grid(), Stiffness::from_data(&data), &u, &mut v, 1).unwrap();
/// assert!(v.iter().all(|value| *value == 0.0));
/// ```
pub fn apply_k(
    grid: &Grid,
    stiffness: Stiffness,
    u: &[f64],
    v: &mut [f64],
    nthreads: usize,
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
    v.fill(0.0);
    bending_action(
        grid,
        stiffness.bending.flexural,
        stiffness.bending.nu,
        u,
        v,
        nthreads,
    )?;
    support_action(grid, stiffness.pillow, stiffness.ks, u, v)?;
    Ok(())
}

/// Собрать полную диагональ `K = K_bending + K_pillow`.
///
/// Решатель использует диагональ как простейший предобусловливатель.
/// `diag` перезаписывается, а не наращивается.
pub fn apply_k_diagonal(
    grid: &Grid,
    stiffness: Stiffness,
    diag: &mut [f64],
    nthreads: usize,
) -> ProjectResult<()> {
    let expected = grid.n_dofs();
    if diag.len() != expected {
        return Err(ProjectError::InvalidArgs(format!(
            "вектор diag имеет длину {}, ожидалось {expected} (n_dofs)",
            diag.len()
        )));
    }
    diag.fill(0.0);
    bending_diagonal(
        grid,
        stiffness.bending.flexural,
        stiffness.bending.nu,
        diag,
        nthreads,
    )?;
    support_diagonal(grid, stiffness.pillow, stiffness.ks, diag)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{Stiffness, apply_k, apply_k_diagonal};
    use crate::ElementalFormsOfLoadAndSupport::load::assemble_load;
    use crate::data::{Bending, Data};

    #[test]
    fn apply_k_of_flat_lift_equals_pillow_contribution() {
        let data = Data::stage_one().expect("данные первого опыта");
        let grid = data.grid();
        let n = grid.n_dofs();

        let mut u = vec![0.0_f64; n];
        for idx in (0..n).step_by(4) {
            u[idx] = 1.0;
        }

        let mut v = vec![0.0_f64; n];
        apply_k(grid, Stiffness::from_data(&data), &u, &mut v, 1).expect("apply_k на плоском поле");

        let mut f = vec![0.0_f64; n];
        assemble_load(grid, data.pillow(), |_, _| 1.0, &mut f).expect("сборка силы на подушке");

        let mut max_diff = 0.0_f64;
        let mut max_v = 0.0_f64;
        for idx in 0..n {
            let diff = (v[idx] - data.ks() * f[idx]).abs();
            if diff > max_diff {
                max_diff = diff;
            }
            if v[idx].abs() > max_v {
                max_v = v[idx].abs();
            }
        }
        assert!(max_v > 1e-3);
        assert!(max_diff < 1e-12, "макс. отклонение от ks·f = {max_diff}");
    }

    #[test]
    fn apply_k_overwrites_output_vector() {
        let data = Data::stage_one().unwrap();
        let grid = data.grid();
        let n = grid.n_dofs();
        let u: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.13).sin()).collect();

        let mut clean = vec![0.0_f64; n];
        apply_k(grid, Stiffness::from_data(&data), &u, &mut clean, 1).unwrap();

        let mut dirty = vec![42.0_f64; n];
        apply_k(grid, Stiffness::from_data(&data), &u, &mut dirty, 1).unwrap();

        for idx in 0..n {
            assert!((clean[idx] - dirty[idx]).abs() < 1e-14);
        }
    }

    #[test]
    fn apply_k_is_symmetric() {
        let data = Data::stage_one().unwrap();
        let grid = data.grid();
        let n = grid.n_dofs();

        let u: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.41).sin()).collect();
        let w: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.17).cos()).collect();

        let mut ku = vec![0.0_f64; n];
        let mut kw = vec![0.0_f64; n];
        apply_k(grid, Stiffness::from_data(&data), &u, &mut ku, 1).unwrap();
        apply_k(grid, Stiffness::from_data(&data), &w, &mut kw, 1).unwrap();

        let lhs: f64 = u.iter().zip(kw.iter()).map(|(a, b)| a * b).sum();
        let rhs: f64 = w.iter().zip(ku.iter()).map(|(a, b)| a * b).sum();
        let norm = lhs.abs().max(rhs.abs()).max(1.0);
        assert!((lhs - rhs).abs() / norm < 1e-10);
    }

    #[test]
    fn apply_k_diagonal_is_positive() {
        let data = Data::stage_one().unwrap();
        let grid = data.grid();
        let mut diag = vec![0.0_f64; grid.n_dofs()];
        apply_k_diagonal(grid, Stiffness::from_data(&data), &mut diag, 1).unwrap();
        for (idx, value) in diag.iter().enumerate() {
            assert!(*value > 0.0, "диагональ в {idx} = {value}");
        }
    }

    #[test]
    fn apply_k_diagonal_overwrites_output_vector() {
        let data = Data::stage_one().unwrap();
        let grid = data.grid();
        let n = grid.n_dofs();

        let mut clean = vec![0.0_f64; n];
        apply_k_diagonal(grid, Stiffness::from_data(&data), &mut clean, 1).unwrap();

        let mut dirty = vec![42.0_f64; n];
        apply_k_diagonal(grid, Stiffness::from_data(&data), &mut dirty, 1).unwrap();
        for idx in 0..n {
            assert!((clean[idx] - dirty[idx]).abs() < 1e-14);
        }
    }

    #[test]
    fn zero_ks_equals_bare_bending() {
        let data = Data::stage_one().unwrap();
        let grid = data.grid();
        let n = grid.n_dofs();
        let u: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.29).sin()).collect();

        let mut full = vec![0.0_f64; n];
        apply_k(
            grid,
            Stiffness {
                ks: 0.0,
                ..Stiffness::from_data(&data)
            },
            &u,
            &mut full,
            1,
        )
        .unwrap();

        let mut pure = vec![0.0_f64; n];
        crate::BfsAndGeometry::bending::bending_action(
            grid,
            data.flexural(),
            data.nu(),
            &u,
            &mut pure,
            1,
        )
        .unwrap();

        for idx in 0..n {
            assert!((full[idx] - pure[idx]).abs() < 1e-14);
        }
    }

    #[test]
    fn wrong_vector_lengths_are_rejected() {
        let data = Data::stage_one().unwrap();
        let grid = data.grid();
        let u_short = vec![0.0_f64; 10];
        let u_ok = vec![0.0_f64; grid.n_dofs()];
        let mut v_ok = vec![0.0_f64; grid.n_dofs()];
        let mut v_short = vec![0.0_f64; 10];
        let mut diag_short = vec![0.0_f64; 10];

        let stiffness = Stiffness {
            bending: Bending {
                flexural: 1.0,
                nu: 0.3,
            },
            ks: 0.0,
            pillow: data.pillow(),
        };
        assert!(apply_k(grid, stiffness, &u_short, &mut v_ok, 1).is_err());
        assert!(apply_k(grid, stiffness, &u_ok, &mut v_short, 1).is_err());
        assert!(apply_k_diagonal(grid, stiffness, &mut diag_short, 1).is_err());
    }
}
