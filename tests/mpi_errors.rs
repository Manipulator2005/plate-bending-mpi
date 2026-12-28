//! Запуск под MPI: mpirun -n 2 <исполняемый файл теста mpi_errors>.
//! После каждого отказа все ранги должны дойти до следующей операции.

use plate_bending::DistributedOperatorsAndCheckpoint::{
    OwnedFree, PcgWorkspace, StripExchange, agree_result, pcg_solve,
};
use plate_bending::ElementalFormsOfLoadAndSupport::bc::hinge_mask;
use plate_bending::cli::vibrations::Config;
use plate_bending::data::Data;
use plate_bending::errors::{ProjectError, ProjectResult};
use plate_bending::mpi::Context;
use plate_bending::parallel::ParallelContext;
use plate_bending::solver::solve_owned;
use plate_bending::{Stage, run};

#[test]
fn one_rank_failure_stops_every_rank() {
    let ctx = Context::initialize().unwrap();
    let fail = ctx.rank() == 1.min(ctx.size() - 1);
    let local = || -> ProjectResult<()> {
        if fail {
            Err(ProjectError::Numerical("ошибка одного ранга".into()))
        } else {
            Ok(())
        }
    };
    let err = agree_result(&ctx, local()).unwrap_err();
    assert_eq!(matches!(err, ProjectError::Numerical(_)), fail);

    // Только один процесс не может прочитать постановку.
    let path = if fail {
        "grids/missing-mpi-test.pmf"
    } else {
        "grids/tensor-3x3.pmf"
    };
    let config = Config::from_args(["plate-vibration", "--input", path]).unwrap();
    assert!(run(Stage::Vibration(&ctx, &config)).is_err());

    // Оба лимита корректны, но при разных лимитах ранги выйдут из цикла в разное время.
    if ctx.size() > 1 {
        let steps = if fail { "2" } else { "1" };
        let config = Config::from_args([
            "plate-vibration",
            "--input",
            "grids/tensor-3x3.pmf",
            "--steps",
            steps,
        ])
        .unwrap();
        assert!(matches!(
            run(Stage::Vibration(&ctx, &config)),
            Err(ProjectError::InvalidArgs(message)) if message.contains("--steps")
        ));
        ctx.barrier();
    }

    let data = Data::stage_one().unwrap();
    let grid = data.grid();
    let free = OwnedFree::new(grid, &ctx, &hinge_mask(grid)).unwrap();
    let pool = agree_result(&ctx, ParallelContext::new(2)).unwrap();
    let mut exchange = StripExchange::new(&ctx, grid, &pool).unwrap();
    // Ошибка на одном ранге должна остановить шаг до копирования скорости и обменов.
    let mut previous = vec![1.0; free.owned_len() + usize::from(fail)];
    let field = || vec![0.0; free.owned_len()];
    let short_field = || vec![0.0; free.len()];
    let result = plate_bending::tmp::newmark::step(
        &ctx,
        grid,
        &mut exchange,
        &free,
        &data,
        0.01,
        0.0,
        plate_bending::tmp::newmark::system_factors(0.01).unwrap(),
        &vec![1.0; free.len()],
        &mut field(),
        &mut field(),
        &mut field(),
        &mut PcgWorkspace::new(free.len(), &pool),
        &mut short_field(),
        &mut short_field(),
        &mut field(),
        &mut field(),
        &mut field(),
        &mut field(),
        &mut field(),
        &mut previous,
        &mut 0.0,
        &mut 0.0,
        &pool,
    );
    assert!(result.is_err());
    assert!(previous.iter().all(|&v| v == 1.0));
    ctx.barrier();

    let u = vec![0.0; free.owned_len()];
    let mut v = u.clone();
    let identity = |_: &_, _, _, x: &[f64; 16]| Ok(*x);

    // Ранг 0 не может отправить столбец. Затем ранг 1 не может вернуть силы.
    let bad = &u[usize::from(ctx.rank() == 0)..];
    assert!(exchange.apply(&identity, grid, &ctx, bad, &mut v).is_err());
    assert!(
        exchange
            .apply(&|_, _, _, x| local().map(|()| *x), grid, &ctx, &u, &mut v)
            .is_err()
    );
    exchange.apply(&identity, grid, &ctx, &u, &mut v).unwrap();

    let mut short = vec![0.0; free.len()];
    let mut wrong = vec![0.0; free.len() + usize::from(fail)];
    assert!(
        exchange
            .apply_free(&identity, grid, &ctx, &free, &short, &mut wrong)
            .is_err()
    );
    assert!(
        exchange
            .apply_free(&identity, grid, &ctx, &free, &wrong, &mut short)
            .is_err()
    );

    let mut workspace = PcgWorkspace::new(1, &pool);
    let copy = |x: &[f64], y: &mut [f64]| {
        y.copy_from_slice(x);
        Ok(())
    };
    // Внутренний PCG полагается на согласование ошибки внутри apply_free.
    let mut owned_workspace = PcgWorkspace::new(free.len(), &pool);
    let rhs = vec![1.0; free.len()];
    let result = solve_owned(
        &ctx,
        grid,
        &free,
        &mut exchange,
        &|_, _, _, x| local().map(|()| *x),
        &copy,
        &mut short,
        &rhs,
        &mut owned_workspace,
        &pool,
    );
    assert!(result.is_err());
    exchange
        .apply_free(&identity, grid, &ctx, &free, &rhs, &mut short)
        .unwrap();

    let reject = |_: &[f64], _: &mut [f64]| local();
    assert!(
        pcg_solve(
            &ctx,
            &reject,
            &copy,
            &mut [0.0],
            &[1.0],
            &mut workspace,
            &pool
        )
        .is_err()
    );
    assert!(
        pcg_solve(
            &ctx,
            &copy,
            &reject,
            &mut [0.0],
            &[1.0],
            &mut workspace,
            &pool
        )
        .is_err()
    );
    ctx.barrier();
}
