//! Линейное решение второго этапа на полосе и цикл по времени.
//!
//! [`solve_owned`] решает систему на свободных неизвестных своего ранга.
//! [`jacobi`] собирает диагональ предобусловливателя.
//! [`execute`] проводит шаги и пишет отчёт. Шаг Ньюмарка лежит в [`crate::tmp`].
//! Силы и диагонали `K` и `C_b` он берёт из [`crate::BfsAndGeometry`].

use std::cell::RefCell;

use super::report::{self, Segment};
use crate::DistributedOperatorsAndCheckpoint::distributed_operator::{
    ElementForce, StripExchange, ranks_agree,
};
use crate::DistributedOperatorsAndCheckpoint::{
    OwnedFree, PcgWorkspace, pcg_solve as distributed_pcg_solve, read_checkpoint, write_checkpoint,
};
use crate::ElementalFormsOfLoadAndSupport::bc::hinge_mask;
use crate::ReductionAndSolution::pcg::{LinearAction, PcgInfo};
use crate::cli::vibrations::Config;
use crate::data::Data;
use crate::errors::{ProjectError, ProjectResult};
use crate::grid::Grid;
use crate::io::load_input;
use crate::mpi::{Context, FileMode, with_file};
use crate::tmp::newmark::{self, SystemFactors};
use crate::tmp::vibration;

/// Постановка системы на свободных неизвестных одного ранга.
pub struct OwnedSystem<'a, 'b, 'c, 'd, 'e> {
    /// Среда MPI. Все ранги входят в вызов вместе.
    pub ctx: &'a Context,
    /// Тензорная сетка.
    pub grid: &'b Grid,
    /// Свободные номера этого ранга.
    pub free: &'c OwnedFree,
    /// Обмен стыка и его буферы. Создаётся один раз на расчёт.
    pub exchange: &'d mut StripExchange<'e>,
}

/// solve_owned(system, operator, prec, x, b, workspace, nthreads) -> Result<PcgInfo, ProjectError>
///
/// Решить систему второго этапа на свободных неизвестных полосы.
///
/// # Arguments
/// - `system`: ранг, сетка, свободные номера и обмен стыка.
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
/// use plate_bending::BfsAndGeometry::bending::bending_element;
/// use plate_bending::DistributedOperatorsAndCheckpoint::{OwnedFree, PcgWorkspace, StripExchange};
/// use plate_bending::ElementalFormsOfLoadAndSupport::bc::hinge_mask;
/// use plate_bending::data::Data;
/// use plate_bending::mpi::Context;
/// use plate_bending::solver::{OwnedSystem, solve_owned};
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
///     &mut OwnedSystem {
///         ctx: &ctx,
///         grid,
///         free: &free,
///         exchange: &mut exchange,
///     },
///     &|grid, i, j, u| bending_element(d, nu)(grid, i, j, u),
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
    system: &mut OwnedSystem<'_, '_, '_, '_, '_>,
    operator: ElementForce<'_>,
    prec: LinearAction<'_>,
    x: &mut [f64],
    b: &[f64],
    workspace: &mut PcgWorkspace,
    nthreads: usize,
) -> ProjectResult<PcgInfo> {
    let OwnedSystem {
        ctx,
        grid,
        free,
        exchange,
    } = system;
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
    diagonal: ElementForce<'_>,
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

struct Motion {
    d: Vec<f64>,
    v: Vec<f64>,
    a: Vec<f64>,
    completed: u64,
    time: f64,
}

/// Продвинуть колебания. Снаружи этот вход закрыт: его выбирает [`crate::run`].
pub(crate) fn execute(ctx: &Context, config: &Config) -> ProjectResult<Segment> {
    let input = load_input(&config.input_path)?;
    let data = vibration::with_viscosity(&input.data)?;
    let grid = data.grid();
    let total = step_count(config.time_end, config.tau)?;
    let free = OwnedFree::new(grid, ctx, &hinge_mask(grid))?;
    let mut exchange = StripExchange::new(ctx, grid);
    let mut output = report::open_output(ctx, config.output_path.as_deref(), config.resume)?;

    let n = free.owned_len();
    let mut motion = if config.resume {
        read_motion(ctx, config, &data, n)?
    } else {
        Motion {
            d: vec![0.0; n],
            v: vec![0.0; n],
            a: vec![0.0; n],
            completed: 0,
            time: 0.0,
        }
    };
    if motion.completed > total {
        return Err(ProjectError::InvalidArgs(
            "контрольная точка дальше запрошенного времени".into(),
        ));
    }

    let mass = SystemFactors {
        mass: 1.0,
        damping: 0.0,
        stiffness: 0.0,
    };
    let step = newmark::system_factors(config.tau)?;
    let mass_diag = jacobi(ctx, grid, &mut exchange, &free, &|grid, i, j, values| {
        newmark::diagonal_of(&data, mass, grid, i, j, values)
    })?;
    let step_diag = jacobi(ctx, grid, &mut exchange, &free, &|grid, i, j, values| {
        newmark::diagonal_of(&data, step, grid, i, j, values)
    })?;
    let mut workspace = PcgWorkspace::new(free.len());
    let mut short_x = vec![0.0; free.len()];
    let mut short_b = vec![0.0; free.len()];
    let mut zeros = vec![0.0; n];
    let mut load_now = vec![0.0; n];
    let mut load_next = vec![0.0; n];
    let mut stiff = vec![0.0; n];
    let mut damp = vec![0.0; n];
    let mut previous_v = vec![0.0; n];

    let mut residual = 0.0;
    let mut iterations = 0usize;
    if !config.resume {
        newmark::load_into(
            ctx,
            grid,
            &mut exchange,
            &data,
            data.q(),
            &mut zeros,
            &mut load_now,
        )?;
        free.restrict_into(&load_now, &mut short_b)?;
        let info = newmark::solve_linear(
            ctx,
            grid,
            &free,
            &mut exchange,
            &data,
            mass,
            &mass_diag,
            &mut short_x,
            &short_b,
            &mut workspace,
            config.threads,
        )?;
        free.expand_into(&short_x, &mut motion.a)?;
        residual = info.residual;
        iterations = info.iterations;
    }

    let mut work = 0.0;
    let mut loss = 0.0;
    let energy_start = vibration::mechanical_energy(
        ctx,
        grid,
        &mut exchange,
        &data,
        &motion.v,
        &motion.d,
        &mut stiff,
    )?;
    let mut center_w = report::center_deflection(ctx, grid, &motion.d);
    if !config.resume {
        report::emit(
            ctx,
            &mut output,
            &report::line(&report::StepLine {
                step: 0,
                time: 0.0,
                energy: energy_start,
                work: 0.0,
                loss: 0.0,
                center_w,
                residual,
                iterations,
            }),
        )?;
    }

    let mut taken = 0u64;
    while motion.completed < total && config.steps.is_none_or(|limit| taken < limit) {
        let info = newmark::step(
            ctx,
            grid,
            &mut exchange,
            &free,
            &data,
            config.tau,
            motion.time,
            step,
            &step_diag,
            &mut motion.d,
            &mut motion.v,
            &mut motion.a,
            &mut workspace,
            &mut short_x,
            &mut short_b,
            &mut zeros,
            &mut load_now,
            &mut load_next,
            &mut stiff,
            &mut damp,
            &mut previous_v,
            &mut work,
            &mut loss,
            config.threads,
        )?;
        motion.completed += 1;
        // Время — число шагов на шаг, а не сумма: сумма копит округление.
        motion.time = motion.completed as f64 * config.tau;
        taken += 1;
        residual = info.residual;
        center_w = report::center_deflection(ctx, grid, &motion.d);
        report::emit(
            ctx,
            &mut output,
            &report::line(&report::StepLine {
                step: motion.completed,
                time: motion.time,
                energy: vibration::mechanical_energy(
                    ctx,
                    grid,
                    &mut exchange,
                    &data,
                    &motion.v,
                    &motion.d,
                    &mut stiff,
                )?,
                work,
                loss,
                center_w,
                residual,
                iterations: info.iterations,
            }),
        )?;
    }

    let energy_end = vibration::mechanical_energy(
        ctx,
        grid,
        &mut exchange,
        &data,
        &motion.v,
        &motion.d,
        &mut stiff,
    )?;
    report::emit(
        ctx,
        &mut output,
        &report::segment_line(energy_start, energy_end, work, loss),
    )?;
    if let Some(path) = &config.checkpoint {
        with_file(ctx, path, FileMode::Write, |file| {
            write_checkpoint(
                ctx,
                file,
                &data,
                motion.completed,
                config.tau,
                motion.time,
                &motion.d,
                &motion.v,
                &motion.a,
            )
        })?;
    }
    Ok(Segment {
        completed_steps: motion.completed,
        energy_start,
        energy_end,
        work,
        loss,
        center_w,
        last_residual: residual,
    })
}

fn step_count(time_end: f64, tau: f64) -> ProjectResult<u64> {
    if !(tau.is_finite() && tau > 0.0 && time_end.is_finite() && time_end >= 0.0) {
        return Err(ProjectError::InvalidArgs(
            "шаг по времени должен быть положительным, а время счёта неотрицательным".into(),
        ));
    }
    let steps = (time_end / tau).round();
    if !steps.is_finite() || (steps * tau - time_end).abs() > 1e-8 * tau {
        return Err(ProjectError::InvalidArgs(
            "время счёта должно быть целым числом шагов".into(),
        ));
    }
    Ok(steps as u64)
}

fn read_motion(ctx: &Context, config: &Config, data: &Data, n: usize) -> ProjectResult<Motion> {
    let path = config
        .checkpoint
        .as_ref()
        .ok_or_else(|| ProjectError::InvalidArgs("для продолжения нужен --checkpoint".into()))?;
    let missing = !path.exists();
    if ctx.allreduce_sum(if missing { 1.0 } else { 0.0 }) != 0.0 {
        return Err(ProjectError::InvalidArgs(
            "файл контрольной точки не найден".into(),
        ));
    }
    let state = with_file(ctx, path, FileMode::Read, |file| {
        read_checkpoint(ctx, file, data)
    })?;
    if (state.header.tau - config.tau).abs() > 1e-12 * config.tau {
        return Err(ProjectError::InvalidArgs(
            "шаг контрольной точки не совпал с --tau".into(),
        ));
    }
    if state.deflection.len() != n || state.velocity.len() != n || state.acceleration.len() != n {
        return Err(ProjectError::DimensionMismatch(
            "кусок контрольной точки не совпал с полосой".into(),
        ));
    }
    Ok(Motion {
        d: state.deflection,
        v: state.velocity,
        a: state.acceleration,
        completed: state.header.completed_steps,
        time: state.header.time,
    })
}

#[cfg(test)]
mod tests {
    use super::solve_owned;
    use crate::BfsAndGeometry::bending::bending_element;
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

        let bending = bending_element(flexural, nu);
        let operator = |grid: &Grid, i: usize, j: usize, u: &[f64; 16]| {
            let mut force = bending(grid, i, j, u)?;
            if data.on_pillow(i, j)? {
                let support = element_support_action(grid.h_xi(i)?, grid.h_yi(j)?, ks, u)?;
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
            &mut super::OwnedSystem {
                ctx: &ctx,
                grid,
                free: &free,
                exchange: &mut exchange,
            },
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
                &mut super::OwnedSystem {
                    ctx: &ctx,
                    grid,
                    free: &free,
                    exchange: &mut exchange,
                },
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
