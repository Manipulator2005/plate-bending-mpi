//! Замер распределённого умножения на `K` и `C_b`: счёт, обмен фиктивными узлами,
//! согласование рангов и всё время.
//!
//! Порядок как в лекциях курса. Сначала `--warmup` умножений вне часов, затем
//! `--repeats` кругов по `--calls` умножений. Перед кругом ранги встречаются
//! на барьере, после круга время каждого участка берётся максимумом по рангам.
//! В строку идёт медиана кругов в секундах на одно умножение, а также самый
//! быстрый и самый медленный круг. Результат умножения сверяется
//! с последовательным `bending_action` и `viscous_action` с допуском `1e-12`.
//!
//! Ранг 0 печатает строку CSV в stdout; `--header` печатает заголовок и выходит.
//! Процессоры потоков всех рангов печатаются в stderr. Если два потока одного
//! узла делят процессор, замер отменяется.
//!
//! Запускается из `scripts/bend-time.sbatch`.

use std::collections::{BTreeSet, HashSet};
use std::process::ExitCode;

use plate_bending::BfsAndGeometry::bending::bending_action;
use plate_bending::BfsAndGeometry::viscous::viscous_action;
use plate_bending::errors::{ProjectError, ProjectResult};
use plate_bending::grid::Grid;
use plate_bending::mpi::{
    ActionTiming, Bending, Context, Distribution, LocalMultiply, LocalWorkspace,
};

const HEADER: &str = "operator,np,threads,cells,dofs,warmup,calls,repeats,\
compute_s,exchange_s,sync_s,total_s,total_min_s,total_max_s,rel_difference";

const TOLERANCE: f64 = 1e-12;
const FLEXURAL: f64 = 1.0;
const NU: f64 = 0.3;
const BENDING: Bending = Bending {
    flexural: FLEXURAL,
    nu: NU,
};

struct Run {
    cells: usize,
    threads: usize,
    warmup: usize,
    calls: usize,
    repeats: usize,
}

enum Request {
    Header,
    Measure(Run),
}

fn request_from_args() -> Request {
    let mut run = Run {
        cells: 64,
        threads: 1,
        warmup: 5,
        calls: 20,
        repeats: 7,
    };
    let mut args = std::env::args().skip(1);
    while let Some(name) = args.next() {
        if name == "--header" {
            return Request::Header;
        }
        let Some(text) = args.next() else {
            eprintln!("{name}: нет значения");
            std::process::exit(2);
        };
        let value: usize = text.parse().unwrap_or_else(|_| {
            eprintln!("{name}: {text} не целое число");
            std::process::exit(2);
        });
        match name.as_str() {
            "--cells" => run.cells = value,
            "--threads" => run.threads = value,
            "--warmup" => run.warmup = value,
            "--calls" => run.calls = value,
            "--repeats" => run.repeats = value,
            _ => {
                eprintln!("неизвестный параметр {name}");
                std::process::exit(2);
            }
        }
    }
    Request::Measure(run)
}

fn stage_two_eta(x: f64, _y: f64) -> f64 {
    0.02 * (1.0 + x)
}

/// Медианы кругов в секундах на одно умножение.
struct Summary {
    compute: f64,
    exchange: f64,
    sync: f64,
    total: f64,
    total_min: f64,
    total_max: f64,
}

fn median(mut values: Vec<f64>) -> f64 {
    values.sort_by(f64::total_cmp);
    let middle = values.len() / 2;
    if values.len() % 2 == 1 {
        values[middle]
    } else {
        0.5 * (values[middle - 1] + values[middle])
    }
}

fn summarize(rounds: &[ActionTiming], calls: usize) -> Summary {
    let per_call = |part: fn(&ActionTiming) -> f64| -> Vec<f64> {
        rounds
            .iter()
            .map(|round| part(round) / calls as f64)
            .collect()
    };
    let totals = per_call(|round| round.total);
    Summary {
        compute: median(per_call(|round| round.compute)),
        exchange: median(per_call(|round| round.exchange)),
        sync: median(per_call(|round| round.sync)),
        total_min: totals.iter().copied().fold(f64::INFINITY, f64::min),
        total_max: totals.iter().copied().fold(0.0, f64::max),
        total: median(totals),
    }
}

/// Прогрев, затем круги между барьерами. Максимум по рангам собирается
/// после круга, вне часов.
fn measure(
    ctx: &Context,
    workspace: &mut LocalWorkspace,
    run: &Run,
    action: &mut impl FnMut(&mut LocalWorkspace) -> ProjectResult<()>,
) -> ProjectResult<Summary> {
    for _ in 0..run.warmup {
        action(workspace)?;
    }
    let mut rounds = Vec::with_capacity(run.repeats);
    for _ in 0..run.repeats {
        ctx.barrier();
        workspace.timing = ActionTiming::default();
        for _ in 0..run.calls {
            action(workspace)?;
        }
        rounds.push(workspace.timing.max_over_ranks(ctx));
    }
    Ok(summarize(&rounds, run.calls))
}

/// Свои ячейки и фиктивные узлы из глобального вектора.
fn scatter_global(dist: &Distribution, table: &[Option<usize>], global: &[f64]) -> Vec<f64> {
    let mut local = vec![0.0; dist.owned.len() + dist.halo.len()];
    for (index, &value) in global.iter().enumerate() {
        if let Some(slot) = table[index] {
            local[slot] = value;
        }
    }
    local
}

/// Печатает процессоры потоков каждого ранга и отказывает, если на одном узле
/// два потока закреплены за одним процессором.
fn check_placement(ctx: &Context, workspace: &LocalWorkspace, threads: usize) -> ProjectResult<()> {
    let placement = workspace.cpus_over_ranks(ctx, threads)?;
    let mut seen = HashSet::new();
    let mut shared = BTreeSet::new();
    for (rank, row) in placement.iter().enumerate() {
        if ctx.rank() == 0 {
            eprintln!("rank {rank}: потоки на CPU {:?}", row.cpus);
        }
        for &cpu in &row.cpus {
            if !seen.insert((row.node, cpu)) {
                shared.insert(cpu);
            }
        }
    }
    if shared.is_empty() {
        Ok(())
    } else {
        Err(ProjectError::InvalidArgs(format!(
            "потоки разных кусков делят CPU {shared:?}: замер отменён"
        )))
    }
}

/// Отказ одного ранга становится отказом всех, чтобы никто не ждал в коллективной операции.
fn agree<T>(ctx: &Context, local: ProjectResult<T>) -> ProjectResult<T> {
    let failed = ctx.allreduce_sum(if local.is_err() { 1.0 } else { 0.0 });
    match local {
        Ok(_) if failed > 0.0 => Err(ProjectError::InvalidArgs(
            "другой MPI-ранг не подготовил замер".into(),
        )),
        local => local,
    }
}

// Структура заводилась, чтобы удобнее передавать аргументы в функции.
struct MeasureCase<'a> {
    dist: &'a Distribution,
    table: &'a [Option<usize>],
    global_u: &'a [f64],
    serial: &'a [f64],
}

fn measure_operator(
    ctx: &Context,
    case: &MeasureCase<'_>,
    workspace: &mut LocalWorkspace,
    run: &Run,
    mut action: impl FnMut(&mut [f64], &mut [f64], &mut LocalWorkspace) -> ProjectResult<()>,
) -> ProjectResult<(Summary, f64)> {
    let mut u = scatter_global(case.dist, case.table, case.global_u);
    let mut v = vec![0.0; u.len()];
    let summary = measure(ctx, workspace, run, &mut |workspace| {
        action(&mut u, &mut v, workspace)
    })?;

    v.fill(0.0);
    action(&mut u, &mut v, workspace)?;
    let difference = case.dist.relative_difference(ctx, &v, case.serial)?;
    Ok((summary, difference))
}

fn print_row(
    ctx: &Context,
    operator: &str,
    run: &Run,
    dofs: usize,
    summary: &Summary,
    difference: f64,
) {
    if ctx.rank() == 0 {
        println!(
            "{operator},{},{},{},{dofs},{},{},{},{:.9},{:.9},{:.9},{:.9},{:.9},{:.9},{:.3e}",
            ctx.size(),
            run.threads,
            run.cells,
            run.warmup,
            run.calls,
            run.repeats,
            summary.compute,
            summary.exchange,
            summary.sync,
            summary.total,
            summary.total_min,
            summary.total_max,
            difference,
        );
    }
}

fn execute(ctx: &Context, run: &Run) -> ProjectResult<()> {
    let lines: Vec<f64> = (0..=run.cells)
        .map(|k| k as f64 / run.cells as f64)
        .collect();
    let grid = Grid::new(&lines, &lines)?;
    let dist = Distribution::connect(ctx, &grid)?;
    let table = agree(ctx, dist.local_of_global(grid.n_dofs()))?;
    let pool = agree(
        ctx,
        plate_bending::parallel::ParallelContext::new(run.threads),
    )?;
    let mut workspace = agree(ctx, dist.prepare_in_pool(&grid, &pool))?;
    check_placement(ctx, &workspace, run.threads)?;

    let global_u: Vec<f64> = (0..grid.n_dofs())
        .map(|index| ((index * 7 + 3) % 11) as f64 - 5.0)
        .collect();
    let mut serial_bending = vec![0.0; grid.n_dofs()];
    bending_action(&grid, FLEXURAL, NU, &global_u, &mut serial_bending, 1)?;
    let mut serial_viscous = vec![0.0; grid.n_dofs()];
    viscous_action(
        &grid,
        &stage_two_eta,
        FLEXURAL,
        NU,
        &global_u,
        &mut serial_viscous,
        1,
    )?;

    let (bending, bending_difference) = measure_operator(
        ctx,
        &MeasureCase {
            dist: &dist,
            table: &table,
            global_u: &global_u,
            serial: &serial_bending,
        },
        &mut workspace,
        run,
        |u, v, workspace| {
            dist.distributed_bending(
                &mut LocalMultiply {
                    ctx,
                    grid: &grid,
                    local_of_global: &table,
                    u,
                    v,
                    workspace,
                    nthreads: run.threads,
                },
                BENDING,
            )
        },
    )?;
    print_row(
        ctx,
        "bending",
        run,
        grid.n_dofs(),
        &bending,
        bending_difference,
    );

    let (viscous, viscous_difference) = measure_operator(
        ctx,
        &MeasureCase {
            dist: &dist,
            table: &table,
            global_u: &global_u,
            serial: &serial_viscous,
        },
        &mut workspace,
        run,
        |u, v, workspace| {
            dist.distributed_viscous(
                &mut LocalMultiply {
                    ctx,
                    grid: &grid,
                    local_of_global: &table,
                    u,
                    v,
                    workspace,
                    nthreads: run.threads,
                },
                &stage_two_eta,
                BENDING,
            )
        },
    )?;
    print_row(
        ctx,
        "viscous",
        run,
        grid.n_dofs(),
        &viscous,
        viscous_difference,
    );

    let worst = bending_difference.max(viscous_difference);
    if worst > TOLERANCE {
        return Err(ProjectError::Numerical(format!(
            "распределённое умножение расходится с последовательным на {worst:.3e}"
        )));
    }
    Ok(())
}

fn main() -> ExitCode {
    let run = match request_from_args() {
        Request::Header => {
            println!("{HEADER}");
            return ExitCode::SUCCESS;
        }
        Request::Measure(run) => run,
    };
    if run.cells < 1 || run.threads < 1 || run.calls < 1 || run.repeats < 1 {
        eprintln!("--cells, --threads, --calls и --repeats должны быть не меньше 1");
        return ExitCode::from(2);
    }

    let ctx = match Context::initialize() {
        Ok(ctx) => ctx,
        Err(error) => {
            eprintln!("{}", error.0);
            return ExitCode::FAILURE;
        }
    };
    match execute(&ctx, &run) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            if ctx.rank() == 0 {
                eprintln!("{error}");
            }
            ExitCode::FAILURE
        }
    }
}
