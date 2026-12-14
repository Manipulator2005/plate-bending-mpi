//! Линейное решение второго этапа на полосе и цикл по времени.
//!
//! [`solve_owned`] решает систему на свободных неизвестных своего ранга.
//! [`jacobi`] собирает диагональ предобусловливателя.
//! [`execute`] проводит шаги. Сам шаг Ньюмарка, энергия и текст отчёта
//! лежат в [`crate::tmp`], пока ветки участников не слиты.

use std::cell::RefCell;

use crate::DistributedOperatorsAndCheckpoint::distributed_operator::{StripExchange, ranks_agree};
use crate::DistributedOperatorsAndCheckpoint::{
    OwnedFree, PcgWorkspace, pcg_solve as distributed_pcg_solve, read_checkpoint, write_checkpoint,
};
use crate::ElementalFormsOfLoadAndSupport::bc::hinge_mask;
use crate::ReductionAndSolution::pcg::PcgInfo;
use crate::cli::vibrations::Config;
use crate::data::Data;
use crate::errors::{ProjectError, ProjectResult};
use crate::grid::Grid;
use crate::io::load_input;
use crate::mpi::{Context, FileMode, with_file};
use crate::tmp::newmark::{self, SystemFactors};
use crate::tmp::vibration::{self, Segment};

/// solve_owned(ctx, grid, free, exchange, operator, prec, x, b, workspace, nthreads) -> Result<PcgInfo, ProjectError>
///
/// Решить систему второго этапа на свободных неизвестных полосы.
///
/// # Arguments
/// - `ctx`: среда MPI. Все ранги входят в вызов вместе.
/// - `grid`: тензорная сетка.
/// - `free`: свободные номера этого ранга.
/// - `exchange`: обмен стыка и его буферы. Создаётся один раз на расчёт.
/// - `operator`: сила элемента по шестнадцати перемещениям. Это матрица шага,
///   например `M + τ/2 C + τ²/4 K`.
/// - `prec`: предобусловливатель на свободном куске этого ранга.
///   Пишет `P^{-1} r` во второй аргумент, как `prec` первого этапа.
/// - `x`: короткий вектор решения. Итерация начинается с его содержимого.
/// - `b`: короткая правая часть той же длины и в том же порядке, что `x`.
/// - `workspace`: рабочие векторы длины `free.len()`.
/// - `nthreads`: число потоков локальных `dot` и `axpy`. Не меньше 1.
///
/// # Description
/// Закреплённые номера при раскладке обнуляются, поэтому след шарнира
/// в систему не входит: его вклад уже должен быть вычтен из `b`.
/// `prec` получает уже короткий вектор своего ранга и сам пишет
/// предобусловленную невязку. На каждой итерации этот же короткий
/// вектор раскладывается в кусок полосы, умножается на `operator`
/// с обменом стыка и собирается обратно.
///
/// # Returns
/// - `iterations`: число принятых направлений.
/// - `residual`: глобальная норма истинной невязки.
///
/// Решение остаётся в `x`.
///
/// # Example
/// ```
/// use plate_bending::BfsAndGeometry::bending::element_bending_action;
/// use plate_bending::DistributedOperatorsAndCheckpoint::{OwnedFree, PcgWorkspace, StripExchange};
/// use plate_bending::ElementalFormsOfLoadAndSupport::bc::hinge_mask;
/// use plate_bending::data::Data;
/// use plate_bending::mpi::Context;
/// use plate_bending::solver::solve_owned;
///
/// let ctx = Context::initialize().unwrap();
/// let data = Data::stage_one().unwrap();
/// let grid = data.grid();
/// let free = OwnedFree::new(grid, &ctx, &hinge_mask(grid)).unwrap();
/// let mut exchange = StripExchange::new(&ctx, grid);
/// let (d, nu) = (data.flexural(), data.nu());
/// let mut x = vec![0.0; free.len()];
/// let b = vec![0.0; free.len()];
/// let mut workspace = PcgWorkspace::new(free.len());
/// let info = solve_owned(
///     &ctx,
///     grid,
///     &free,
///     &mut exchange,
///     &|grid, i, j, u| element_bending_action(grid.h_xi(i)?, grid.h_yi(j)?, d, nu, u),
///     &|residual, z| {
///         z.clone_from_slice(residual);
///         Ok(())
///     },
///     &mut x,
///     &b,
///     &mut workspace,
///     1,
/// )
/// .unwrap();
/// assert!(info.residual < 1e-8);
/// assert!(x.iter().all(|value| *value == 0.0));
/// ```
pub fn solve_owned(
    ctx: &Context,
    grid: &Grid,
    free: &OwnedFree,
    exchange: &mut StripExchange<'_>,
    operator: &dyn Fn(&Grid, usize, usize, &[f64; 16]) -> ProjectResult<[f64; 16]>,
    prec: &dyn Fn(&[f64], &mut [f64]) -> ProjectResult<()>,
    x: &mut [f64],
    b: &[f64],
    workspace: &mut PcgWorkspace,
    nthreads: usize,
) -> ProjectResult<PcgInfo> {
    // обработка ошибок до распределённого решения, чтобы все ранги согласились
    let ready = nthreads > 0
        && x.len() == free.len()
        && b.len() == free.len()
        && workspace.len() == free.len();
    if !ranks_agree(ctx, ready) {
        if nthreads == 0 {
            return Err(ProjectError::InvalidArgs(
                "solve_owned needs at least one thread".into(),
            ));
        }
        if x.len() != free.len() || b.len() != free.len() || workspace.len() != free.len() {
            return Err(ProjectError::DimensionMismatch(
                "solve_owned: x, b and workspace must have the free length of this rank".into(),
            ));
        }
        return Err(ProjectError::InvalidArgs(
            "один из процессов отверг распределённое решение".into(),
        ));
    }

    // PCG требует `Fn`, а обмен меняет свои буферы.
    let exchange = RefCell::new(exchange);
    let matvec = |x_short: &[f64], y_short: &mut [f64]| {
        exchange
            .borrow_mut()
            .apply_free(operator, grid, ctx, free, x_short, y_short)
    };
    distributed_pcg_solve(ctx, prec, &matvec, x, b, workspace, nthreads)
}

/// jacobi(ctx, grid, exchange, free, diagonal) -> Result<Vec<f64>, ProjectError>
///
/// Диагональ предобусловливателя на свободных номерах этого ранга.
///
/// # Arguments
/// - `ctx`: среда MPI. Все ранги входят в вызов вместе.
/// - `grid`: тензорная сетка.
/// - `exchange`: обмен стыка.
/// - `free`: свободные номера этого ранга.
/// - `diagonal`: тот же локальный оператор, что у [`StripExchange::apply`].
///   Четвёртый аргумент — перемещения элемента; диагональ от них не зависит.
///
/// # Description
/// Элементные числа собираются на полосе и укорачиваются до свободных номеров.
/// Нуль или нечисло на любом ранге отвергает диагональ.
///
/// # Returns
/// - `Vec<f64>`: положительная диагональ длины `free.len()`.
///
/// # Example
/// ```
/// use plate_bending::data::Data;
/// use plate_bending::mpi::Context;
/// use plate_bending::solver::jacobi;
/// use plate_bending::DistributedOperatorsAndCheckpoint::{OwnedFree, StripExchange};
/// use plate_bending::ElementalFormsOfLoadAndSupport::bc::hinge_mask;
///
/// let ctx = Context::initialize().expect("MPI");
/// if ctx.size() != 1 {
///     return;
/// }
/// let data = Data::stage_one().unwrap();
/// let grid = data.grid();
/// let free = OwnedFree::new(grid, &ctx, &hinge_mask(grid)).unwrap();
/// let mut exchange = StripExchange::new(&ctx, grid);
/// let diag = jacobi(&ctx, grid, &mut exchange, &free, &|_, _, _, _| Ok([1.0; 16])).unwrap();
/// assert_eq!(diag.len(), free.len());
/// assert!(diag.iter().all(|value| *value > 0.0));
/// ```
pub fn jacobi(
    ctx: &Context,
    grid: &Grid,
    exchange: &mut StripExchange<'_>,
    free: &OwnedFree,
    diagonal: &dyn Fn(&Grid, usize, usize, &[f64; 16]) -> ProjectResult<[f64; 16]>,
) -> ProjectResult<Vec<f64>> {
    let zeros = vec![0.0; free.owned_len()];
    let mut owned = vec![0.0; free.owned_len()];
    exchange.apply(diagonal, grid, ctx, &zeros, &mut owned)?;
    let mut diag = vec![0.0; free.len()];
    free.restrict_into(&owned, &mut diag)?;
    let positive = diag.iter().all(|value| value.is_finite() && *value > 0.0);
    if ctx.allreduce_sum(if positive { 0.0 } else { 1.0 }) != 0.0 {
        return Err(ProjectError::Numerical(
            "Diagonal on free degrees of freedom must be positive".into(),
        ));
    }
    Ok(diag)
}

#[cfg(test)]
mod tests {
    use super::solve_owned;
    use crate::BfsAndGeometry::bending::element_bending_action;
    use crate::DistributedOperatorsAndCheckpoint::{OwnedFree, PcgWorkspace, StripExchange};
    use crate::ElementalFormsOfLoadAndSupport::bc::hinge_mask;
    use crate::ElementalFormsOfLoadAndSupport::free::{free_diagonal, reduced_rhs};
    use crate::ElementalFormsOfLoadAndSupport::load::assemble_load;
    use crate::data::Data;
    use crate::grid::Grid;
    use crate::mpi::Context;
    use crate::solver::solve;
    use crate::tmp::forms::element_support_action;

    #[test]
    fn one_rank_matches_the_static_solution() {
        let ctx = Context::initialize().expect("MPI");
        if ctx.size() != 1 {
            return;
        }
        let data = Data::stage_one().unwrap();
        let serial = solve(&data, 1).unwrap();
        let grid = data.grid();
        let mask = hinge_mask(grid);
        let free = OwnedFree::new(grid, &ctx, &mask).unwrap();
        let (flexural, nu, ks) = (data.flexural(), data.nu(), data.ks());

        let mut load = vec![0.0; grid.n_dofs()];
        let q = data.q();
        assemble_load(grid, data.load(), move |_, _| q, &mut load).unwrap();
        let rhs = reduced_rhs(grid, flexural, nu, ks, data.pillow(), &mask, &load, 1).unwrap();
        let mut on_free = vec![0.0; grid.n_dofs()];
        for (k, &global) in mask.free.iter().enumerate() {
            on_free[global] = rhs[k];
        }
        let mut b = Vec::new();
        for j in 0..grid.y_lines().len() {
            for i in 0..grid.x_lines().len() {
                for &global in &grid.node_dofs(i, j).unwrap() {
                    if mask.is_free(global) {
                        b.push(on_free[global]);
                    }
                }
            }
        }

        let operator = |grid: &Grid, i: usize, j: usize, u: &[f64; 16]| {
            let (hx, hy) = (grid.h_xi(i)?, grid.h_yi(j)?);
            let mut force = element_bending_action(hx, hy, flexural, nu, u)?;
            if data.on_pillow(i, j)? {
                let support = element_support_action(hx, hy, ks, u)?;
                for (slot, extra) in force.iter_mut().zip(support) {
                    *slot += extra;
                }
            }
            Ok(force)
        };
        let diag_free = free_diagonal(grid, flexural, nu, ks, data.pillow(), &mask, 1).unwrap();
        let mut diag_full = vec![0.0; grid.n_dofs()];
        for (k, &global) in mask.free.iter().enumerate() {
            diag_full[global] = diag_free[k];
        }
        let mut diag = Vec::new();
        for j in 0..grid.y_lines().len() {
            for i in 0..grid.x_lines().len() {
                for &global in &grid.node_dofs(i, j).unwrap() {
                    if mask.is_free(global) {
                        diag.push(diag_full[global]);
                    }
                }
            }
        }
        let prec = |residual: &[f64], z: &mut [f64]| {
            for (zi, (&ri, &aii)) in z.iter_mut().zip(residual.iter().zip(&diag)) {
                *zi = ri / aii;
            }
            Ok(())
        };

        let mut x = vec![0.0; free.len()];
        let mut workspace = PcgWorkspace::new(free.len());
        let mut exchange = StripExchange::new(&ctx, grid);
        let info = solve_owned(
            &ctx,
            grid,
            &free,
            &mut exchange,
            &operator,
            &prec,
            &mut x,
            &b,
            &mut workspace,
            1,
        )
        .unwrap();
        assert!(info.residual < 1e-8, "residual {}", info.residual);

        let mut full = vec![0.0; grid.n_dofs()];
        let mut k = 0;
        for j in 0..grid.y_lines().len() {
            for i in 0..grid.x_lines().len() {
                for &global in &grid.node_dofs(i, j).unwrap() {
                    if mask.is_free(global) {
                        full[global] = x[k];
                        k += 1;
                    }
                }
            }
        }
        for (global, (got, want)) in full.iter().zip(&serial.displacement).enumerate() {
            assert!((got - want).abs() < 1e-6, "dof {global}: {got} vs {want}");
        }

        assert!(
            solve_owned(
                &ctx,
                grid,
                &free,
                &mut exchange,
                &operator,
                &prec,
                &mut [],
                &b,
                &mut workspace,
                1,
            )
            .is_err()
        );
    }
}
