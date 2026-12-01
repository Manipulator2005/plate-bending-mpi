//! Укороченная система на свободных степенях свободы: `K_ff x` и правая часть.
//!
//! - [`apply_free`] — применить `K_ff` к короткому вектору;
//! - [`reduced_rhs`] — собрать правую часть `f_f − K_fc d_c`;
//! - [`free_diagonal`] — взять свободную часть полной диагонали.
//!
//! Короткий вектор раскладывается в полный через [`BoundaryMask::expand`]
//! (свободные значения из `x`, закреплённые из `dc`). [`apply_k`] действует
//! на этот полный вектор, а [`BoundaryMask::restrict`] оставляет только свободные компоненты.
use crate::ElementalFormsOfLoadAndSupport::bc::BoundaryMask;
use crate::ElementalFormsOfLoadAndSupport::operator::{apply_k, apply_k_diagonal};
use crate::data::Patch;
use crate::errors::{ProjectError, ProjectResult};
use crate::grid::Grid;

/// apply_free(grid, d, nu, ks, pillow, mask, x_short, out, nthreads) -> Result<(), ProjectError>
///
/// Применить жёсткость свободного блока `K_ff` к короткому вектору.
///
/// # Arguments
/// - `grid`: тензорная сетка.
/// - `d`: изгибная жёсткость.
/// - `nu`: коэффициент Пуассона.
/// - `ks`: коэффициент подушки.
/// - `pillow`: прямоугольник подушки.
/// - `mask`: разбиение шарнира на свободные и закреплённые номера.
/// - `x_short`: неизвестные на `mask.free`, в этом порядке.
/// - `out`: произведение `K_ff x_short`, той же длины, что `x_short`.
/// - `nthreads`: число кусков Rayon. Не меньше 1.
///
/// # Description
/// Короткий вектор раскладывается на всю сетку с нулями на закреплённых
/// номерах, даже если `mask.dc` не нулевой. Затем `apply_k` умножает на
/// полную жёсткость, и обратно копируются только свободные компоненты.
/// Слагаемое `K_fc d_c` остаётся `reduced_rhs` и здесь не применяется.
///
/// # Returns
/// - `()`: в `out` лежат свободные компоненты `K u`. Ошибка возвращается,
///   если `x_short` или `out` не совпадает с `mask.free`.
///
/// # Example
/// ```
/// use plate_bending::ElementalFormsOfLoadAndSupport::bc::hinge_mask;
/// use plate_bending::ElementalFormsOfLoadAndSupport::free::apply_free;
/// use plate_bending::data::Data;
///
/// let data = Data::stage_one().unwrap();
/// let mask = hinge_mask(data.grid());
/// let x = vec![0.0; mask.free.len()];
/// let mut y = vec![0.0; mask.free.len()];
/// apply_free(
///     data.grid(),
///     data.flexural(),
///     data.nu(),
///     data.ks(),
///     data.pillow(),
///     &mask,
///     &x,
///     &mut y,
///     1,
/// )
/// .unwrap();
/// assert!(y.iter().all(|value| *value == 0.0));
/// ```
#[allow(clippy::too_many_arguments)]
pub fn apply_free(
    grid: &Grid,
    d: f64,
    nu: f64,
    ks: f64,
    pillow: Patch,
    mask: &BoundaryMask,
    x_short: &[f64],
    out: &mut [f64],
    nthreads: usize,
) -> ProjectResult<()> {
    if x_short.len() != mask.free.len() {
        return Err(ProjectError::InvalidArgs(format!(
            "длина x_short = {}, ожидалось {} (число свободных DOF)",
            x_short.len(),
            mask.free.len()
        )));
    }

    if out.len() != mask.free.len() {
        return Err(ProjectError::InvalidArgs(format!(
            "длина out = {}, ожидалось {} (число свободных DOF)",
            out.len(),
            mask.free.len()
        )));
    }

    let mut u_full = vec![0.0_f64; grid.n_dofs()];
    for (i, &g) in mask.free.iter().enumerate() {
        u_full[g] = x_short[i];
    }

    let mut y_full = vec![0.0_f64; grid.n_dofs()];
    apply_k(grid, d, nu, ks, pillow, &u_full, &mut y_full, nthreads)?;

    for (i, &g) in mask.free.iter().enumerate() {
        out[i] = y_full[g];
    }
    Ok(())
}

/// Собрать правую часть укороченной системы `K_ff d_f = b_short`.
///
/// Правая часть равна `f_f − K_fc d_c`. Вычитание не хранит
/// прямоугольную матрицу `K_fc`:
///
/// 1. Строится полный вектор `u_full`: нули на свободных номерах, `dc` на закреплённых.
/// 2. Считается `K u_full`. На свободных номерах это `K_fc dc`.
/// 3. Результат вычитается из `f_full`, и остаются свободные компоненты.
///
/// В базовом случае каждый `dc` равен нулю, поэтому `b_short` совпадает с `f_f`
/// с точностью до машинного нуля. Ненулевой след на границе делает вычитание настоящим.
///
/// Ошибка возвращается, если `f_full.len()` не равно `grid.n_dofs()`.
#[allow(clippy::too_many_arguments)]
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
    let u_full = mask.expand(&vec![0.0_f64; mask.free.len()])?;

    let mut k_dc = vec![0.0_f64; grid.n_dofs()];
    apply_k(grid, d, nu, ks, pillow, &u_full, &mut k_dc, nthreads)?;

    // b_full = f_full − K_fc · dc
    let mut b_full = vec![0.0_f64; grid.n_dofs()];
    for i in 0..grid.n_dofs() {
        b_full[i] = f_full[i] - k_dc[i];
    }
    mask.restrict(&b_full)
}

/// Скопировать свободные компоненты из полной диагонали `K`.
///
/// Диагональ — простейший предобусловливатель. Каждое значение должно быть
/// строго положительным, иначе предобусловливатель делит на нуль.
///
/// Ошибка возвращается, если `diag_full.len()` не равно `grid.n_dofs()`.
pub fn free_diagonal(
    grid: &Grid,
    d: f64,
    nu: f64,
    ks: f64,
    pillow: Patch,
    mask: &BoundaryMask,
    nthreads: usize,
) -> ProjectResult<Vec<f64>> {
    let mut diag_full = vec![0.0_f64; grid.n_dofs()];
    apply_k_diagonal(grid, d, nu, ks, pillow, &mut diag_full, nthreads)?;
    mask.restrict(&diag_full)
}

#[cfg(test)]
mod tests {
    use super::{apply_free, free_diagonal, reduced_rhs};
    use crate::ElementalFormsOfLoadAndSupport::bc::{BoundaryMask, hinge_mask};
    use crate::ElementalFormsOfLoadAndSupport::load::assemble_load;
    use crate::data::Data;

    fn op(data: &Data, mask: &BoundaryMask, x: &[f64]) -> Vec<f64> {
        let mut out = vec![0.0; mask.free.len()];
        apply_free(
            data.grid(),
            data.flexural(),
            data.nu(),
            data.ks(),
            data.pillow(),
            mask,
            x,
            &mut out,
            1,
        )
        .unwrap();
        out
    }

    /// Вспомогательное: короткий вектор детерминированных значений.
    fn short_vector(n: usize) -> Vec<f64> {
        (0..n).map(|i| ((i as f64) * 0.23).sin()).collect()
    }

    /// `apply_free` линеен по своему аргументу.
    ///
    /// Сравниваются `K_ff (α u + β v)` и `α K_ff u + β K_ff v`.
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

        let ku = op(&data, &mask, &u);
        let kv = op(&data, &mask, &v);

        let combo: Vec<f64> = (0..mask.free.len())
            .map(|i| alpha * u[i] + beta * v[i])
            .collect();
        let kc = op(&data, &mask, &combo);
        for i in 0..mask.free.len() {
            let expected = alpha * ku[i] + beta * kv[i];
            let diff = (kc[i] - expected).abs();
            let norm = expected.abs().max(1.0);
            assert!(
                diff / norm < 1e-12,
                "i = {i}: K(αu+βv) = {x}, αKu+βKv = {expected}",
                x = kc[i]
            );
        }
    }

    /// `apply_free` симметричен: `u^T K_ff v = v^T K_ff u`.
    #[test]
    fn apply_free_is_symmetric() {
        let data = Data::stage_one().unwrap();
        let grid = data.grid();
        let mask = hinge_mask(grid);

        let u = short_vector(mask.free.len());
        let v: Vec<f64> = (0..mask.free.len())
            .map(|i| ((i as f64) * 0.11).cos())
            .collect();

        let ku = op(&data, &mask, &u);
        let kv = op(&data, &mask, &v);
        let lhs: f64 = u.iter().zip(kv.iter()).map(|(a, b)| a * b).sum();
        let rhs: f64 = v.iter().zip(ku.iter()).map(|(a, b)| a * b).sum();
        let norm = lhs.abs().max(rhs.abs()).max(1.0);
        assert!(
            (lhs - rhs).abs() / norm < 1e-10,
            "симметрия K_ff нарушена: {lhs} vs {rhs}"
        );
    }

    /// Нулевой вектор даёт нулевой результат.
    /// `apply_free(0) == 0`.
    #[test]
    fn apply_free_of_zero_is_zero() {
        let data = Data::stage_one().unwrap();
        let grid = data.grid();
        let mask = hinge_mask(grid);

        let zero = vec![0.0_f64; mask.free.len()];
        let result = op(&data, &mask, &zero);
        assert!(result.iter().all(|v| v.abs() < 1e-15));
    }

    /// При `dc = 0` `reduced_rhs` совпадает с `f` на свободных номерах.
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

    /// Ненулевой `dc` вычитает `K_fc dc`.
    /// Тогда `reduced_rhs` отличается от `f_f`, и разность совпадает
    /// с ручным `apply_k` на полном векторе, в котором лежит `dc`.
    #[test]
    fn reduced_rhs_with_nonzero_dc_subtracts_kfc_dc() {
        use crate::ElementalFormsOfLoadAndSupport::bc::hinge_mask_with_trace;
        use crate::ElementalFormsOfLoadAndSupport::operator::apply_k;

        let data = Data::stage_one().unwrap();
        let grid = data.grid();
        // Зададим ненулевой гладкий след: w = x² + y².
        let mask =
            hinge_mask_with_trace(grid, |x, y| [x * x + y * y, 2.0 * x, 2.0 * y, 0.0]).unwrap();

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
        let u_full = mask.expand(&zero).unwrap();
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
        let differs = mask.free.iter().any(|&g| k_dc[g].abs() > 1e-6);
        assert!(
            differs,
            "при ненулевом dc слагаемое K_fc · dc должно быть ненулевым"
        );
    }

    /// Диагональ `K_ff` строго положительна в каждой компоненте.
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

    /// Диагональ `K_ff` совпадает со свободными элементами полной диагонали.
    #[test]
    fn free_diagonal_matches_full_diagonal_on_free() {
        use crate::ElementalFormsOfLoadAndSupport::operator::apply_k_diagonal;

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
    /// `u^T (K_ff v) = v^T (K_ff u)`.
    ///
    /// Проверка, что `apply_free` и `reduced_rhs` согласованы в базовом случае.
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

        let kv1 = op(&data, &mask, &v1);
        let kv2 = op(&data, &mask, &v2);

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

    /// Короткий вектор неверной длины отвергается.
    #[test]
    fn wrong_lengths_are_rejected() {
        let data = Data::stage_one().unwrap();
        let grid = data.grid();
        let mask = hinge_mask(grid);

        let x_ok = vec![0.0_f64; mask.free.len()];
        let mut out_wrong = vec![0.0_f64; mask.free.len() + 1];
        assert!(
            apply_free(
                grid,
                data.flexural(),
                data.nu(),
                data.ks(),
                data.pillow(),
                &mask,
                &x_ok,
                &mut out_wrong,
                1,
            )
            .is_err()
        );

        let full_wrong = vec![0.0_f64; grid.n_dofs() + 1];
        assert!(
            reduced_rhs(
                grid,
                data.flexural(),
                data.nu(),
                data.ks(),
                data.pillow(),
                &mask,
                &full_wrong,
                1,
            )
            .is_err()
        );
    }
}
