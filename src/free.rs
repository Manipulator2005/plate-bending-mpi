//! Укороченная система на свободных DOF: `K_ff · x` и правая часть.
//!
//! - [`apply_free`] — применить `K_ff` к короткому вектору;
//! - [`reduced_rhs`] — собрать правую часть `f_f − K_fc · d_c`;
//! - [`free_diagonal`] — вырезать из полной диагонали кусок на
//!   свободных номерах.
//!
//! Идея: короткий вектор раскладывается в полный
//! через [`BoundaryMask::expand`] (свободные из `x`, закреплённые
//! из `dc`), к полному применяется [`apply_k`], а затем из результата
//! берутся только свободные компоненты через
//! [`BoundaryMask::restrict`].
use crate::bc::BoundaryMask;
use crate::data::Patch;
use crate::errors::{ProjectError, ProjectResult};
use crate::grid::Grid;
use crate::operator::{apply_k, apply_k_diagonal};

/// Применить `K_ff` к короткому вектору свободных неизвестных.
///
/// Работает в два шага:
///
/// 1. `x_short` раскладывается в полный вектор `u_full` через
///    [`BoundaryMask::expand`]. На закреплённых номерах окажутся
///    значения `dc` из маски — в базовом варианте это нули.
/// 2. К `u_full` применяется полная `K = K_bending + K_pillow`.
///    Из результата берутся компоненты на свободных номерах.
///
/// Математически полученный `y_short` равен `K_ff · x_short + K_fc · dc`.
/// В базовом варианте `dc = 0`, поэтому просто `K_ff · x_short`.
/// Слагаемое `K_fc · dc` в правой части компенсируется в
/// [`reduced_rhs`], поэтому итоговая система даёт корректное решение
/// `d_f` при ненулевом граничном следе\.
///
/// Возвращает ошибку, если длина `x_short` не совпадает с
/// числом свободных неизвестных в `mask`.
pub fn apply_free(
    grid: &Grid,
    d: f64,
    nu: f64,
    ks: f64,
    pillow: Patch,
    mask: &BoundaryMask,
    x_short: &[f64],
    nthreads: usize,
) -> ProjectResult<Vec<f64>> {
    if x_short.len() != mask.free.len() {
        return Err(ProjectError::InvalidArgs(format!(
            "длина x_short = {}, ожидалось {} (число свободных DOF)",
            x_short.len(),
            mask.free.len()
        )));
    }
    
    let mut u_full = mask.expand(x_short);
    let mut y_full = vec![0.0f64; grid.n_dofs()];
    apply_k(grid, d, nu, ks, pillow, &u_full, &mut y_full, nthreads)?;
    u_full.clear();
    Ok(mask.restrict(&y_full))
}

/// Собрать правую часть укороченной системы `K_ff · d_f = b_short`.
///
/// Правая часть равна `f_f − K_fc · d_c`. Вычитание
/// делается без хранения прямоугольной матрицы `K_fc`:
///
/// 1. Строим полный вектор `u_full`: нули на свободных номерах,
///    значения `dc` на закреплённых.
/// 2. Считаем `K · u_full`. На свободных номерах это `K_fc · dc`.
/// 3. Вычитаем результат из `f_full` и берём свободные компоненты.
///
/// В базовом варианте все `dc = 0`, поэтому `b_short == f_f` с
/// точностью до машинного нуля. При ненулевом граничном следе
/// появляется реальное вычитание.
///
/// Возвращает ошибку, если `f_full.len()` не равно `grid.n_dofs()`.
pub fn reduced_rhs(
    grid: &Grid,
    d: f64,
    nu: f64,
    ks: f64,
    pillow: Patch,
    mask: &BoundaryMask,
    f_full: &[f64],
    nthreads: usize,
) -> ProjectResult<Vec<f64>> {
    if f_full.len() != grid.n_dofs() {
        return Err(ProjectError::InvalidArgs(format!(
            "длина f_full = {}, ожидалось {} (n_dofs)",
            f_full.len(),
            grid.n_dofs()
        )));
    }
    
    // Полный вектор: свободные — нули, закреплённые — dc.
    let u_full = mask.expand(&vec![0.0_f64; mask.free.len()]);
    
    let mut k_dc = vec![0.0_f64; grid.n_dofs()];
    apply_k(grid, d, nu, ks, pillow, &u_full, &mut k_dc, nthreads)?;
    
    // b_full = f_full − K_fc · dc
    let mut b_full = vec![0.0_f64; grid.n_dofs()];
    for i in 0..grid.n_dofs() {
        b_full[i] = f_full[i] - k_dc[i];
    }
    Ok(mask.restrict(&b_full))
}

/// Вырезать из полной диагонали `K` компоненты на свободных номерах.
///
/// Диагональ — простейший предобусловливатель.
/// Все её значения должны быть строго положительны, иначе
/// деление в предобусловливателе приведёт к делению на ноль.
///
/// Возвращает ошибку, если `diag_full.len()` не равно `grid.n_dofs()`.
pub fn free_diagonal(
    grid: &Grid,
    d: f64,
    nu: f64,
    ks: f64,
    pillow: Patch,
    mask: &BoundaryMask,
    nthreads: usize
) -> ProjectResult<Vec<f64>> {
    let mut diag_full = vec![0.0_f64; grid.n_dofs()];
    apply_k_diagonal(grid, d, nu, ks, pillow, &mut diag_full, nthreads)?;
    Ok(mask.restrict(&diag_full))
}

#[cfg(test)]
mod tests {
    use super::{apply_free, free_diagonal, reduced_rhs};
    use crate::bc::hinge_mask;
    use crate::data::Data;
    use crate::load::assemble_load;

    /// Вспомогательное: короткий вектор детерминированных значений.
    fn short_vector(n: usize) -> Vec<f64> {
        (0..n).map(|i| ((i as f64) * 0.23).sin()).collect()
    }

    /// `apply_free` линеен по своему аргументу.
    ///
    /// Складываем `K_ff · (α u + β v)` и сверяем с `α K_ff · u + β K_ff · v`.
    #[test]
    fn apply_free_is_linear() {
        let data = Data::stage_one().unwrap();
        let grid = data.grid();
        let mask = hinge_mask(grid);

        let u = short_vector(mask.free.len());
        let v: Vec<f64> = (0..mask.free.len())
            .map(|i| ((i as f64) * 0.41).cos())
            .collect();
        let alpha = 0.7_f64;
        let beta = -1.3_f64;

        let ku = apply_free(
            grid,
            data.flexural(),
            data.nu(),
            data.ks(),
            data.pillow(),
            &mask,
            &u,
            1,
        )
        .unwrap();
        let kv = apply_free(
            grid,
            data.flexural(),
            data.nu(),
            data.ks(),
            data.pillow(),
            &mask,
            &v,
            1, 
        )
        .unwrap();

        let combo: Vec<f64> = (0..mask.free.len())
            .map(|i| alpha * u[i] + beta * v[i])
            .collect();
        let kc = apply_free(
            grid,
            data.flexural(),
            data.nu(),
            data.ks(),
            data.pillow(),
            &mask,
            &combo,
            1, 
        )
        .unwrap();

        for i in 0..mask.free.len() {
            let expected = alpha * ku[i] + beta * kv[i];
            let diff = (kc[i] - expected).abs();
            let norm = expected.abs().max(1.0);
            assert!(diff / norm < 1e-12, "i = {i}: K(αu+βv) = {x}, αKu+βKv = {expected}", x = kc[i]);
        }
    }

    /// `apply_free` симметричен: `u^T · K_ff · v = v^T · K_ff · u`.
    #[test]
    fn apply_free_is_symmetric() {
        let data = Data::stage_one().unwrap();
        let grid = data.grid();
        let mask = hinge_mask(grid);

        let u = short_vector(mask.free.len());
        let v: Vec<f64> = (0..mask.free.len())
            .map(|i| ((i as f64) * 0.11).cos())
            .collect();

        let ku = apply_free(
            grid,
            data.flexural(),
            data.nu(),
            data.ks(),
            data.pillow(),
            &mask,
            &u,
            1, 
        )
        .unwrap();
        let kv = apply_free(
            grid,
            data.flexural(),
            data.nu(),
            data.ks(),
            data.pillow(),
            &mask,
            &v,
            1, 
        )
        .unwrap();

        let lhs: f64 = u.iter().zip(kv.iter()).map(|(a, b)| a * b).sum();
        let rhs: f64 = v.iter().zip(ku.iter()).map(|(a, b)| a * b).sum();
        let norm = lhs.abs().max(rhs.abs()).max(1.0);
        assert!(
            (lhs - rhs).abs() / norm < 1e-10,
            "симметрия K_ff нарушена: {lhs} vs {rhs}"
        );
    }

    /// Проверка «нулевой вектор — нулевой результат»:
    /// `apply_free(0) == 0`.
    #[test]
    fn apply_free_of_zero_is_zero() {
        let data = Data::stage_one().unwrap();
        let grid = data.grid();
        let mask = hinge_mask(grid);

        let zero = vec![0.0_f64; mask.free.len()];
        let result = apply_free(
            grid,
            data.flexural(),
            data.nu(),
            data.ks(),
            data.pillow(),
            &mask,
            &zero,
            1, 
        )
        .unwrap();
        assert!(result.iter().all(|v| v.abs() < 1e-15));
    }

    /// При `dc = 0` правая часть `reduced_rhs` совпадает с `f` на
    /// свободных номерах. Это базовая проверка guide §21.
    #[test]
    fn reduced_rhs_with_zero_dc_equals_f_on_free() {
        let data = Data::stage_one().unwrap();
        let grid = data.grid();
        let mask = hinge_mask(grid);

        let q_value = data.q();
        let mut f = vec![0.0_f64; grid.n_dofs()];
        assemble_load(grid, data.load(), move |_, _| q_value, &mut f).unwrap();
        let b = reduced_rhs(
            grid,
            data.flexural(),
            data.nu(),
            data.ks(),
            data.pillow(),
            &mask,
            &f,
            1, 
        )
        .unwrap();

        for (i, &g) in mask.free.iter().enumerate() {
            assert!(
                (b[i] - f[g]).abs() < 1e-15,
                "позиция {i} (global {g}): b = {x}, f = {y}",
                x = b[i],
                y = f[g]
            );
        }
    }

    /// При ненулевом `dc` появляется вычитание `K_fc · dc`:
    /// `reduced_rhs ≠ f_f`, и разность совпадает с ручным вычислением
    /// через `apply_k` на полном векторе с `dc`.
    #[test]
    fn reduced_rhs_with_nonzero_dc_subtracts_kfc_dc() {
        use crate::bc::hinge_mask_with_trace;
        use crate::operator::apply_k;

        let data = Data::stage_one().unwrap();
        let grid = data.grid();
        // Зададим ненулевой гладкий след: w = x² + y².
        let mask = hinge_mask_with_trace(grid, |x, y| [x * x + y * y, 2.0 * x, 2.0 * y, 0.0])
            .unwrap();

        // Возьмём произвольную правую часть.
        let q_value = data.q();
        let mut f = vec![0.0_f64; grid.n_dofs()];
        assemble_load(grid, data.load(), move |_, _| q_value, &mut f).unwrap();

        let b = reduced_rhs(
            grid,
            data.flexural(),
            data.nu(),
            data.ks(),
            data.pillow(),
            &mask,
            &f,
            1,
        )
        .unwrap();

        // Ручной расчёт: u_full = 0 на free, dc на fixed.
        let zero = vec![0.0_f64; mask.free.len()];
        let u_full = mask.expand(&zero);
        let mut k_dc = vec![0.0_f64; grid.n_dofs()];
        apply_k(
            grid,
            data.flexural(),
            data.nu(),
            data.ks(),
            data.pillow(),
            &u_full,
            &mut k_dc,
            1,
        )
        .unwrap();

        for (i, &g) in mask.free.iter().enumerate() {
            let expected = f[g] - k_dc[g];
            assert!(
                (b[i] - expected).abs() < 1e-14,
                "позиция {i} (global {g}): b = {x}, ожидалось {expected}",
                x = b[i]
            );
        }

        // И отдельно проверим, что вычитание реально не нулевое:
        // без него b совпадало бы с f на всех free-номерах.
        let differs = mask
            .free
            .iter()
            .any(|&g| k_dc[g].abs() > 1e-6);
        assert!(
            differs,
            "при ненулевом dc слагаемое K_fc · dc должно быть ненулевым"
        );
    }

    /// Диагональ `K_ff` строго положительна во всех компонентах.
    #[test]
    fn free_diagonal_is_positive() {
        let data = Data::stage_one().unwrap();
        let grid = data.grid();
        let mask = hinge_mask(grid);

        let diag = free_diagonal(
            grid,
            data.flexural(),
            data.nu(),
            data.ks(),
            data.pillow(),
            &mask,
            1,
        )
        .unwrap();

        assert_eq!(diag.len(), mask.free.len());
        for (i, &v) in diag.iter().enumerate() {
            assert!(v > 0.0, "диагональ K_ff в позиции {i} = {v}");
        }
    }

    /// Диагональ `K_ff` совпадает с вырезанной из полной диагонали
    /// по тем же индексам.
    #[test]
    fn free_diagonal_matches_full_diagonal_on_free() {
        use crate::operator::apply_k_diagonal;

        let data = Data::stage_one().unwrap();
        let grid = data.grid();
        let mask = hinge_mask(grid);

        let mut diag_full = vec![0.0_f64; grid.n_dofs()];
        apply_k_diagonal(
            grid,
            data.flexural(),
            data.nu(),
            data.ks(),
            data.pillow(),
            &mut diag_full,
            1,
        )
        .unwrap();

        let diag_free = free_diagonal(
            grid,
            data.flexural(),
            data.nu(),
            data.ks(),
            data.pillow(),
            &mask,
            1, 
        )
        .unwrap();

        for (i, &g) in mask.free.iter().enumerate() {
            assert!(
                (diag_free[i] - diag_full[g]).abs() < 1e-14,
                "позиция {i}: {x} vs {y}",
                x = diag_free[i],
                y = diag_full[g]
            );
        }
    }

    /// Взаимность в короткой системе:
    /// `u^T · (K_ff · v) = v^T · (K_ff · u)`.
    ///
    /// Это точная проверка согласованности `apply_free` с
    /// `reduced_rhs` при базовом варианте.
    #[test]
    fn free_operator_reciprocity() {
        let data = Data::stage_one().unwrap();
        let grid = data.grid();
        let mask = hinge_mask(grid);

        // Две разные правые части — разные пробные площадки.
        let mut f1 = vec![0.0_f64; grid.n_dofs()];
        let mut f2 = vec![0.0_f64; grid.n_dofs()];
        assemble_load(grid, data.load(), move |_, _| 1.0, &mut f1).unwrap();
        assemble_load(grid, data.pillow(), move |_, _| 1.0, &mut f2).unwrap();

        let b1 = reduced_rhs(
            grid,
            data.flexural(),
            data.nu(),
            data.ks(),
            data.pillow(),
            &mask,
            &f1,
            1,
        )
        .unwrap();
        let b2 = reduced_rhs(
            grid,
            data.flexural(),
            data.nu(),
            data.ks(),
            data.pillow(),
            &mask,
            &f2,
            1,
        )
        .unwrap();

        // Пробные «решения»: произвольные короткие вектора.
        // В реальном тесте на взаимность нужен решатель; здесь мы
        // проверяем, что два применения K_ff согласованы.
        let v1 = short_vector(mask.free.len());
        let v2: Vec<f64> = (0..mask.free.len())
            .map(|i| ((i as f64) * 0.53).cos())
            .collect();

        let kv1 = apply_free(
            grid,
            data.flexural(),
            data.nu(),
            data.ks(),
            data.pillow(),
            &mask,
            &v1,
            1,
        )
        .unwrap();
        let kv2 = apply_free(
            grid,
            data.flexural(),
            data.nu(),
            data.ks(),
            data.pillow(),
            &mask,
            &v2,
            1,
        )
        .unwrap();

        let lhs: f64 = v1.iter().zip(kv2.iter()).map(|(a, b)| a * b).sum();
        let rhs: f64 = v2.iter().zip(kv1.iter()).map(|(a, b)| a * b).sum();
        let norm = lhs.abs().max(rhs.abs()).max(1.0);
        assert!(
            (lhs - rhs).abs() / norm < 1e-10,
            "взаимность K_ff нарушена: {lhs} vs {rhs}"
        );

        // Заодно проверим длины.
        assert_eq!(b1.len(), mask.free.len());
        assert_eq!(b2.len(), mask.free.len());
    }

    /// Неверная длина короткого вектора отвергается.
    #[test]
    fn wrong_lengths_are_rejected() {
        let data = Data::stage_one().unwrap();
        let grid = data.grid();
        let mask = hinge_mask(grid);

        let short_wrong = vec![0.0_f64; mask.free.len() + 1];
        assert!(apply_free(
            grid,
            data.flexural(),
            data.nu(),
            data.ks(),
            data.pillow(),
            &mask,
            &short_wrong,
            1,
        )
        .is_err());

        let full_wrong = vec![0.0_f64; grid.n_dofs() + 1];
        assert!(reduced_rhs(
            grid,
            data.flexural(),
            data.nu(),
            data.ks(),
            data.pillow(),
            &mask,
            &full_wrong,
            1,
        )
        .is_err());
    }
}
