//! Линейное решение второго этапа на полосе и цикл по времени.
//!
//! [`solve_owned`] решает систему на свободных неизвестных своего ранга.
//! [`jacobi`] собирает диагональ предобусловливателя.
//! [`execute`] проводит шаги и пишет отчёт. Сам шаг Ньюмарка и энергия
//! лежат в [`crate::tmp`], пока ветки участников не слиты.

use mpi::collective::SystemOperation;
use mpi::traits::{Communicator, CommunicatorCollectives, Root};
use std::cell::RefCell;
use std::sync::Mutex;

use super::report::{self, Segment};
use crate::DistributedOperatorsAndCheckpoint::checkpoint::parameter_checksum;
use crate::DistributedOperatorsAndCheckpoint::distributed_operator::prepare_owned;
use crate::DistributedOperatorsAndCheckpoint::distributed_pcg::pcg_solve_collective;
use crate::DistributedOperatorsAndCheckpoint::{
    OwnedFree, PcgWorkspace, StripExchange, agree_result, read_checkpoint, write_checkpoint,
};
use crate::ElementalFormsOfLoadAndSupport::bc::hinge_mask;
use crate::ReductionAndSolution::pcg::PcgInfo;
use crate::cli::vibrations::Config;
use crate::data::Data;
use crate::errors::{ProjectError, ProjectResult};
use crate::grid::Grid;
use crate::io::load_input;
use crate::mpi::{Context, FileMode, with_file};
use crate::parallel::ParallelContext;
use crate::tmp::newmark::{self, SystemFactors};
use crate::tmp::vibration;

/// solve_owned(ctx, grid, free, exchange, operator, prec, x, b, workspace, pool) -> Result<PcgInfo, ProjectError>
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
/// - `pool`: пул Rayon для локальных векторных операций.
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
/// use plate_bending::parallel::ParallelContext;
/// use plate_bending::solver::solve_owned;
///
/// let ctx = Context::initialize().unwrap();
/// let data = Data::stage_one().unwrap();
/// let grid = data.grid();
/// let free = OwnedFree::new(grid, &ctx, &hinge_mask(grid)).unwrap();
/// let pool = ParallelContext::new(1).unwrap();
/// let mut exchange = StripExchange::new(&ctx, grid, &pool).unwrap();
/// let (d, nu) = (data.flexural(), data.nu());
/// let mut x = vec![0.0; free.len()];
/// let b = vec![0.0; free.len()];
/// let mut workspace = PcgWorkspace::new(free.len(), &pool);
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
///     &pool,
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
    operator: &(dyn Fn(&Grid, usize, usize, &[f64; 16]) -> ProjectResult<[f64; 16]> + Sync),
    prec: &dyn Fn(&[f64], &mut [f64]) -> ProjectResult<()>,
    x: &mut [f64],
    b: &[f64],
    workspace: &mut PcgWorkspace,
    pool: &ParallelContext,
) -> ProjectResult<PcgInfo> {
    // Остальные размеры и число потоков проверяет сам распределённый PCG.
    let ready = if x.len() == free.len() {
        Ok(())
    } else {
        Err(ProjectError::DimensionMismatch(
            "solve_owned: x must have the free length of this rank".into(),
        ))
    };
    agree_result(ctx, ready)?;

    // PCG требует `Fn`, а обмен меняет свои буферы.
    let exchange = RefCell::new(exchange);
    let matvec = |x_short: &[f64], y_short: &mut [f64]| {
        exchange
            .borrow_mut()
            .apply_free(operator, grid, ctx, free, x_short, y_short)
    };
    pcg_solve_collective(ctx, prec, &matvec, x, b, workspace, pool)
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
/// use plate_bending::parallel::ParallelContext;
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
/// let pool = ParallelContext::new(1).unwrap();
/// let mut exchange = StripExchange::new(&ctx, grid, &pool).unwrap();
/// let diag = jacobi(&ctx, grid, &mut exchange, &free, &|_, _, _, _| Ok([1.0; 16])).unwrap();
/// assert_eq!(diag.len(), free.len());
/// assert!(diag.iter().all(|value| *value > 0.0));
/// ```
pub fn jacobi(
    ctx: &Context,
    grid: &Grid,
    exchange: &mut StripExchange<'_>,
    free: &OwnedFree,
    diagonal: &(dyn Fn(&Grid, usize, usize, &[f64; 16]) -> ProjectResult<[f64; 16]> + Sync),
) -> ProjectResult<Vec<f64>> {
    let pool = exchange.pool();
    let (zeros, mut owned) = prepare_owned(free.owned_len(), pool);
    exchange.apply(diagonal, grid, ctx, &zeros, &mut owned)?;
    let mut diag = motion_field(free.len(), pool, None);
    let local = free.restrict_into(&owned, &mut diag).and_then(|()| {
        if !diag.iter().all(|value| value.is_finite() && *value > 0.0) {
            return Err(ProjectError::Numerical(
                "Diagonal on free degrees of freedom must be positive".into(),
            ));
        }
        Ok(diag)
    });
    agree_result(ctx, local)
}

struct Motion {
    d: Vec<f64>,
    v: Vec<f64>,
    a: Vec<f64>,
    completed: u64,
    time: f64,
}

/// Первое касание поля движения. При перезапуске переносим по одному
/// полю, чтобы не держать в памяти вторую копию сразу всех трёх векторов.
fn motion_field(n: usize, pool: &ParallelContext, source: Option<Vec<f64>>) -> Vec<f64> {
    if n == 0 {
        return Vec::new();
    }
    let mut field = Box::<[f64]>::new_uninit_slice(n);
    let block = n.div_ceil(pool.nthreads());
    let chunks: Vec<_> = field.chunks_mut(block).map(Mutex::new).collect();
    pool.install(|| {
        rayon::broadcast(|worker| {
            if let Some(chunk) = chunks.get(worker.index()) {
                let start = worker.index() * block;
                let mut values = chunk.lock().expect("участок принадлежит одному потоку");
                for (offset, slot) in values.iter_mut().enumerate() {
                    slot.write(source.as_ref().map_or(0.0, |src| src[start + offset]));
                }
            }
        });
    });
    // SAFETY: участков не больше, чем потоков, и broadcast завершил
    // запись каждого элемента до преобразования в Vec.
    unsafe { field.assume_init() }.into_vec()
}

/// До первого обмена сверяем постановку и параметры, определяющие ход расчёта.
/// Число потоков локально для ранга, а отчёт открывает только ранг 0.
fn check_launch(ctx: &Context, config: &Config, data: &Data) -> ProjectResult<()> {
    if ctx.size() == 1 {
        return Ok(());
    }
    let checkpoint = config
        .checkpoint
        .as_deref()
        .map(|path| path.as_os_str().as_encoded_bytes());
    let fields = [
        ("--steps", u64::from(config.steps.is_some())),
        ("--steps", config.steps.unwrap_or_default()),
        ("--time", config.time_end.to_bits()),
        ("--tau", config.tau.to_bits()),
        ("--resume", u64::from(config.resume)),
        ("--checkpoint", u64::from(checkpoint.is_some())),
        (
            "--checkpoint",
            checkpoint.map_or(0, |path| path.len() as u64),
        ),
        ("размер сетки по x", data.grid().n_x() as u64),
        ("размер сетки по y", data.grid().n_y() as u64),
        ("контрольная сумма постановки", parameter_checksum(data)),
    ];
    let values = fields.map(|(_, value)| value);
    let (mut low, mut high) = (values, values);
    ctx.world
        .all_reduce_into(&values[..], &mut low[..], SystemOperation::min());
    ctx.world
        .all_reduce_into(&values[..], &mut high[..], SystemOperation::max());
    if let Some(i) = low.iter().zip(high).position(|(&a, b)| a != b) {
        return Err(ProjectError::InvalidArgs(format!(
            "MPI-процессы задали разные значения параметра {}",
            fields[i].0
        )));
    }

    // Теперь все ранги входят в эту ветку вместе и принимают одинаковое число байтов.
    if let Some(path) = checkpoint {
        let mut reference = path.to_vec();
        ctx.world
            .process_at_rank(0)
            .broadcast_into(&mut reference[..]);
        if ctx.allreduce_sum(f64::from(reference != path)) != 0.0 {
            return Err(ProjectError::InvalidArgs(
                "MPI-процессы задали разные пути --checkpoint".into(),
            ));
        }
    }
    Ok(())
}

/// Защищаем вход и контрольную точку до открытия отчёта с усечением.
fn check_files(config: &Config) -> ProjectResult<()> {
    use std::os::unix::fs::MetadataExt;
    use std::path::Path;

    fn same_file(a: &Path, b: &Path) -> std::io::Result<bool> {
        if a == b {
            return Ok(true);
        }
        if a.try_exists()? && b.try_exists()? {
            let (x, y) = (a.metadata()?, b.metadata()?);
            return Ok(x.dev() == y.dev() && x.ino() == y.ino());
        }
        // Два ещё не созданных файла могут иметь разные пути к одному каталогу.
        if a.file_name() != b.file_name() {
            return Ok(false);
        }
        let parent = |p: &Path| {
            p.parent()
                .filter(|dir| !dir.as_os_str().is_empty())
                .unwrap_or(Path::new("."))
                .canonicalize()
        };
        Ok(parent(a)? == parent(b)?)
    }

    let output = config.output_path.as_deref();
    let checkpoint = config.checkpoint.as_deref();
    for path in output.into_iter().chain(checkpoint) {
        if same_file(&config.input_path, path)? {
            return Err(ProjectError::InvalidArgs(
                "входной файл нельзя использовать для записи отчёта или контрольной точки".into(),
            ));
        }
    }
    if let (Some(report), Some(state)) = (output, checkpoint)
        && same_file(report, state)?
    {
        return Err(ProjectError::InvalidArgs(
            "отчёт и контрольная точка должны записываться в разные файлы".into(),
        ));
    }
    Ok(())
}

/// Продвинуть колебания. Снаружи этот вход закрыт: его выбирает [`crate::run`].
pub(crate) fn execute(ctx: &Context, config: &Config) -> ProjectResult<Segment> {
    let data = agree_result(
        ctx,
        load_input(&config.input_path).and_then(|input| vibration::with_viscosity(&input.data)),
    )?;
    let grid = data.grid();
    let total = agree_result(ctx, step_count(config.time_end, config.tau))?;
    check_launch(ctx, config, &data)?;
    agree_result(ctx, check_files(config))?;
    let free = agree_result(ctx, OwnedFree::new(grid, ctx, &hinge_mask(grid)))?;
    let pool = agree_result(ctx, ParallelContext::new(config.threads))?;
    let mut exchange = StripExchange::new(ctx, grid, &pool)?;
    let mut output = report::open_output(ctx, config.output_path.as_deref(), config.resume)?;

    let n = free.owned_len();
    let mut motion = if config.resume {
        read_motion(ctx, config, &data, n, &pool)?
    } else {
        Motion {
            d: motion_field(n, &pool, None),
            v: motion_field(n, &pool, None),
            a: motion_field(n, &pool, None),
            completed: 0,
            time: 0.0,
        }
    };
    let ready = if motion.completed > total {
        Err(ProjectError::InvalidArgs(
            "контрольная точка дальше запрошенного времени".into(),
        ))
    } else {
        Ok(())
    };
    agree_result(ctx, ready)?;

    let mass = SystemFactors {
        mass: 1.0,
        damping: 0.0,
        stiffness: 0.0,
    };
    let step = agree_result(ctx, newmark::system_factors(config.tau))?;
    let mass_diag = jacobi(ctx, grid, &mut exchange, &free, &|grid, i, j, _| {
        newmark::diagonal_of(&data, mass, grid, i, j)
    })?;
    let step_diag = jacobi(ctx, grid, &mut exchange, &free, &|grid, i, j, _| {
        newmark::diagonal_of(&data, step, grid, i, j)
    })?;
    let mut workspace = PcgWorkspace::new(free.len(), &pool);
    let (mut short_x, mut short_b) = prepare_owned(free.len(), &pool);
    let (mut load_now, mut load_next) = prepare_owned(n, &pool);
    let (mut stiff, mut damp) = prepare_owned(n, &pool);
    let (mut zeros, mut previous_v) = prepare_owned(n, &pool);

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
        agree_result(ctx, free.restrict_into(&load_now, &mut short_b))?;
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
            &pool,
        )?;
        agree_result(ctx, free.expand_into(&short_x, &mut motion.a))?;
        residual = info.residual;
        iterations = info.iterations;
    }

    let mut work = 0.0;
    let mut loss = 0.0;
    let energy_start = vibration::mechanical_energy(
        ctx,
        &pool,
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
            &report::line(
                0,
                0.0,
                energy_start,
                0.0,
                0.0,
                center_w,
                residual,
                iterations,
            ),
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
            &pool,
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
            &report::line(
                motion.completed,
                motion.time,
                vibration::mechanical_energy(
                    ctx,
                    &pool,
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
                info.iterations,
            ),
        )?;
    }

    let energy_end = vibration::mechanical_energy(
        ctx,
        &pool,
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

fn read_motion(
    ctx: &Context,
    config: &Config,
    data: &Data,
    n: usize,
    pool: &ParallelContext,
) -> ProjectResult<Motion> {
    let path = agree_result(
        ctx,
        config
            .checkpoint
            .as_ref()
            .ok_or_else(|| ProjectError::InvalidArgs("для продолжения нужен --checkpoint".into())),
    )?;
    let missing = !path.exists();
    if ctx.allreduce_sum(if missing { 1.0 } else { 0.0 }) != 0.0 {
        return Err(ProjectError::InvalidArgs(
            "файл контрольной точки не найден".into(),
        ));
    }
    let state = with_file(ctx, path, FileMode::Read, |file| {
        read_checkpoint(ctx, file, data)
    })?;
    let ready = if (state.header.tau - config.tau).abs() > 1e-12 * config.tau {
        Err(ProjectError::InvalidArgs(
            "шаг контрольной точки не совпал с --tau".into(),
        ))
    } else if state.deflection.len() != n
        || state.velocity.len() != n
        || state.acceleration.len() != n
    {
        Err(ProjectError::DimensionMismatch(
            "кусок контрольной точки не совпал с полосой".into(),
        ))
    } else {
        Ok(())
    };
    agree_result(ctx, ready)?;
    Ok(Motion {
        d: motion_field(n, pool, Some(state.deflection)),
        v: motion_field(n, pool, Some(state.velocity)),
        a: motion_field(n, pool, Some(state.acceleration)),
        completed: state.header.completed_steps,
        time: state.header.time,
    })
}

#[cfg(test)]
mod tests {
    use super::{ParallelContext, motion_field, solve_owned};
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
    fn motion_fields_start_at_zero_or_restore_checkpoint_values() {
        for threads in [1, 3, 8] {
            let pool = ParallelContext::new(threads).unwrap();
            for n in [0, 1, 5, 24, 65537] {
                assert_eq!(motion_field(n, &pool, None), vec![0.0; n]);
                let source: Vec<_> = (0..n).map(|i| i as f64 - 0.5).collect();
                assert_eq!(motion_field(n, &pool, Some(source.clone())), source);
            }
        }
    }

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
        let pool = ParallelContext::new(1).unwrap();
        let mut workspace = PcgWorkspace::new(free.len(), &pool);
        let mut exchange = StripExchange::new(&ctx, grid, &pool).unwrap();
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
            &pool,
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
                &pool,
            )
            .is_err()
        );
    }
}
