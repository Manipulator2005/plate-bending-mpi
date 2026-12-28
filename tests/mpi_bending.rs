//! Распределённое умножение на `K` и `C_b` под MPI.
//!
//! `MPI_Init` допускается один раз на процесс, поэтому тест живёт в своём бинарнике.
//! Запуск на нескольких процессах:
//! `mpirun -np 3 target/debug/deps/mpi_bending-<хеш>`.

use plate_bending::BfsAndGeometry::bending::{assemble_elements, bending_action, bending_diagonal};
use plate_bending::BfsAndGeometry::viscous::{viscous_action, viscous_element_diagonal};
use plate_bending::errors::{ProjectError, ProjectResult};
use plate_bending::grid::Grid;
use plate_bending::mpi::{
    ActionTiming, Bending, Context, Distribution, InverseDiagonal, LocalMultiply, LocalWorkspace,
    NeighborDofs,
};

fn stage_one() -> Grid {
    Grid::new(&[0.0, 0.2, 0.5, 0.8, 1.0], &[0.0, 0.25, 0.5, 0.75, 1.0]).unwrap()
}

fn stage_two_eta(x: f64, _y: f64) -> f64 {
    0.02 * (1.0 + x)
}

#[test]
fn halo_messages_move_the_interface_and_check_the_vectors() {
    let ctx = Context::initialize().expect("MPI");
    let grid = stage_one();
    let dist = Distribution::new(&grid, ctx.rank(), ctx.size()).unwrap();
    let table = dist.local_of_global(grid.n_dofs()).unwrap();

    let mut too_long = vec![0.0; dist.owned.len() + dist.halo.len() + 1];
    let length_error = dist.exchange_halo(&ctx, &table, &mut too_long);

    let owned_len = 1;
    let outside_owned = Distribution {
        elements: 0..0,
        owned: vec![0],
        halo: vec![1],
        from_left: None,
        to_right: Some(NeighborDofs {
            rank: ctx.rank(),
            global: vec![0],
        }),
    };
    let mut outside_local = vec![0.0, 0.0];
    let outside_owned_error =
        outside_owned.exchange_halo(&ctx, &[Some(owned_len), Some(0)], &mut outside_local);

    let missing = Distribution {
        elements: 0..0,
        owned: vec![0],
        halo: vec![1],
        from_left: Some(NeighborDofs {
            rank: ctx.rank(),
            global: vec![1],
        }),
        to_right: None,
    };
    let mut missing_local = vec![0.0, 0.0];
    let missing_error = missing.exchange_halo(&ctx, &[Some(0), None], &mut missing_local);

    let mut local = vec![-1.0; dist.owned.len() + dist.halo.len()];
    for (slot, &global) in dist.owned.iter().enumerate() {
        local[slot] = global as f64;
    }
    let exchanged = dist.exchange_halo(&ctx, &table, &mut local);

    let mut force_too_long = vec![0.0; dist.owned.len() + dist.halo.len() + 1];
    let force_length_error = dist.return_halo(&ctx, &table, &mut force_too_long);

    let outside_halo = Distribution {
        elements: 0..0,
        owned: vec![0],
        halo: vec![1],
        from_left: Some(NeighborDofs {
            rank: ctx.rank(),
            global: vec![1],
        }),
        to_right: None,
    };
    let mut outside_halo_local = vec![0.0, 0.0];
    let outside_halo_error =
        outside_halo.return_halo(&ctx, &[Some(1), Some(0)], &mut outside_halo_local);

    let force_outside_owned = Distribution {
        elements: 0..0,
        owned: vec![0],
        halo: vec![1],
        from_left: None,
        to_right: Some(NeighborDofs {
            rank: ctx.rank(),
            global: vec![0],
        }),
    };
    let mut force_owned_local = vec![0.0, 0.0];
    let force_outside_owned_error =
        force_outside_owned.return_halo(&ctx, &[Some(1), Some(0)], &mut force_owned_local);

    let force_missing = Distribution {
        elements: 0..0,
        owned: vec![0],
        halo: vec![1],
        from_left: Some(NeighborDofs {
            rank: ctx.rank(),
            global: vec![1],
        }),
        to_right: None,
    };
    let mut force_missing_local = vec![0.0, 0.0];
    let force_missing_error =
        force_missing.return_halo(&ctx, &[Some(0), None], &mut force_missing_local);

    const OWN: f64 = 10.0;
    let mut force = vec![0.0; dist.owned.len() + dist.halo.len()];
    for value in force.iter_mut().take(dist.owned.len()) {
        *value = OWN;
    }
    for (offset, &global) in dist.halo.iter().enumerate() {
        force[dist.owned.len() + offset] = global as f64;
    }
    let returned = dist.return_halo(&ctx, &table, &mut force);
    let owned = dist.owned.clone();
    let halo = dist.halo.clone();
    let interface = dist.to_right.as_ref().map(|right| right.global.clone());
    let actions_match = distributed_actions_match_serial(&ctx, &grid);
    let diagonals_match = distributed_diagonals_match_serial(&ctx, &grid);
    let timing_ok = timing_accumulates_and_takes_the_slowest_rank(&ctx, &grid);
    let lists_ok = lists_are_exchanged_and_checked(&ctx, &grid);
    drop(ctx);

    assert!(matches!(
        length_error,
        Err(ProjectError::DimensionMismatch(_))
    ));
    assert!(matches!(
        outside_owned_error,
        Err(ProjectError::OutOfBounds(_))
    ));
    assert!(matches!(missing_error, Err(ProjectError::OutOfBounds(_))));
    exchanged.unwrap();
    for (slot, &global) in owned.iter().enumerate() {
        assert_eq!(local[slot], global as f64);
    }
    for (offset, &global) in halo.iter().enumerate() {
        assert_eq!(local[owned.len() + offset], global as f64);
    }

    assert!(matches!(
        force_length_error,
        Err(ProjectError::DimensionMismatch(_))
    ));
    assert!(matches!(
        outside_halo_error,
        Err(ProjectError::OutOfBounds(_))
    ));
    assert!(matches!(
        force_outside_owned_error,
        Err(ProjectError::OutOfBounds(_))
    ));
    assert!(matches!(
        force_missing_error,
        Err(ProjectError::OutOfBounds(_))
    ));
    returned.unwrap();
    for (slot, &global) in owned.iter().enumerate() {
        let expected = match &interface {
            Some(globals) if globals.binary_search(&global).is_ok() => OWN + global as f64,
            _ => OWN,
        };
        assert_eq!(force[slot], expected);
    }
    for (offset, &global) in halo.iter().enumerate() {
        assert_eq!(force[owned.len() + offset], global as f64);
    }
    assert!(actions_match);
    assert!(diagonals_match);
    assert!(timing_ok);
    assert!(lists_ok);
}

fn distributed_actions_match_serial(ctx: &Context, grid: &Grid) -> bool {
    let dist = Distribution::connect(ctx, grid).unwrap();
    let table = dist.local_of_global(grid.n_dofs()).unwrap();
    let global_u: Vec<f64> = (0..grid.n_dofs())
        .map(|index| ((index * 7 + 3) % 11) as f64 - 5.0)
        .collect();
    let mut serial_bending = vec![0.0; grid.n_dofs()];
    bending_action(grid, 1.0, 0.3, &global_u, &mut serial_bending, 1).unwrap();
    let mut serial_viscous = vec![0.0; grid.n_dofs()];
    viscous_action(
        grid,
        &stage_two_eta,
        1.0,
        0.3,
        &global_u,
        &mut serial_viscous,
        1,
    )
    .unwrap();

    let mut ok = true;
    for &nthreads in &[1usize, 3] {
        ok &= matches_serial(
            &dist,
            grid,
            &table,
            &global_u,
            &serial_bending,
            nthreads,
            |u, v, workspace, threads| {
                dist.distributed_bending(
                    &mut LocalMultiply {
                        ctx,
                        grid,
                        local_of_global: &table,
                        u,
                        v,
                        workspace,
                        nthreads: threads,
                    },
                    Bending {
                        flexural: 1.0,
                        nu: 0.3,
                    },
                )
            },
        );
        ok &= matches_serial(
            &dist,
            grid,
            &table,
            &global_u,
            &serial_viscous,
            nthreads,
            |u, v, workspace, threads| {
                dist.distributed_viscous(
                    &mut LocalMultiply {
                        ctx,
                        grid,
                        local_of_global: &table,
                        u,
                        v,
                        workspace,
                        nthreads: threads,
                    },
                    &stage_two_eta,
                    Bending {
                        flexural: 1.0,
                        nu: 0.3,
                    },
                )
            },
        );
    }

    let mut u = scatter_global(&dist, &table, &global_u);
    let mut v = vec![0.0; dist.owned.len() + dist.halo.len()];
    let mut workspace = dist.prepare(grid, 3).unwrap();
    ok &= dist
        .distributed_bending(
            &mut LocalMultiply {
                ctx,
                grid,
                local_of_global: &table,
                u: &mut u,
                v: &mut v,
                workspace: &mut workspace,
                nthreads: 0,
            },
            Bending {
                flexural: 1.0,
                nu: 0.3,
            },
        )
        .is_err();
    ok &= dist
        .distributed_bending(
            &mut LocalMultiply {
                ctx,
                grid,
                local_of_global: &table,
                u: &mut u,
                v: &mut v,
                workspace: &mut workspace,
                nthreads: 1,
            },
            Bending {
                flexural: 1.0,
                nu: 0.3,
            },
        )
        .is_err();
    ctx.allreduce_sum(if ok { 0.0 } else { 1.0 }) == 0.0
}

fn distributed_diagonals_match_serial(ctx: &Context, grid: &Grid) -> bool {
    let dist = Distribution::connect(ctx, grid).unwrap();
    let table = dist.local_of_global(grid.n_dofs()).unwrap();
    let global_u: Vec<f64> = (0..grid.n_dofs()).map(|index| index as f64).collect();
    let bending = Bending {
        flexural: 1.0,
        nu: 0.3,
    };
    let mut serial_bending = vec![0.0; grid.n_dofs()];
    bending_diagonal(grid, 1.0, 0.3, &mut serial_bending, 1).unwrap();
    let mut serial_viscous = vec![0.0; grid.n_dofs()];
    let viscous = viscous_element_diagonal(&stage_two_eta, 1.0, 0.3);
    assemble_elements(grid, 1, &mut serial_viscous, |i, j, _| {
        viscous(grid, i, j, &[0.0; 16])
    })
    .unwrap();

    let mut ok = true;
    for &nthreads in &[1usize, 3] {
        ok &= matches_serial(
            &dist,
            grid,
            &table,
            &global_u,
            &serial_bending,
            nthreads,
            |u, v, workspace, threads| {
                let multiply = &mut LocalMultiply {
                    ctx,
                    grid,
                    local_of_global: &table,
                    u,
                    v,
                    workspace,
                    nthreads: threads,
                };
                dist.distributed_bending_diagonal(multiply, bending)
            },
        );
        ok &= matches_serial(
            &dist,
            grid,
            &table,
            &global_u,
            &serial_viscous,
            nthreads,
            |u, v, workspace, threads| {
                let multiply = &mut LocalMultiply {
                    ctx,
                    grid,
                    local_of_global: &table,
                    u,
                    v,
                    workspace,
                    nthreads: threads,
                };
                dist.distributed_viscous_diagonal(multiply, &stage_two_eta, bending)
            },
        );
    }

    let owned_diagonal: Vec<f64> = dist
        .owned
        .iter()
        .map(|&global| serial_bending[global])
        .collect();
    let r: Vec<f64> = dist.owned.iter().map(|&global| global as f64).collect();
    let mut z = vec![0.0; r.len()];
    ok &= InverseDiagonal::new(&owned_diagonal).is_ok_and(|inverse| {
        inverse.apply(&r, &mut z).is_ok()
            && z.iter()
                .zip(&r)
                .zip(&owned_diagonal)
                .all(|((z, r), d)| (z * d - r).abs() <= 1e-12 * r.abs().max(1.0))
    });
    ctx.allreduce_sum(if ok { 0.0 } else { 1.0 }) == 0.0
}

fn scatter_global(dist: &Distribution, table: &[Option<usize>], global: &[f64]) -> Vec<f64> {
    let mut local = vec![0.0; dist.owned.len() + dist.halo.len()];
    for (index, &value) in global.iter().enumerate() {
        if let Some(slot) = table[index] {
            local[slot] = value;
        }
    }
    local
}

fn matches_serial(
    dist: &Distribution,
    grid: &Grid,
    table: &[Option<usize>],
    global_u: &[f64],
    serial: &[f64],
    nthreads: usize,
    mut action: impl FnMut(&mut [f64], &mut [f64], &mut LocalWorkspace, usize) -> ProjectResult<()>,
) -> bool {
    let mut u = scatter_global(dist, table, global_u);
    let mut v = vec![1.0; dist.owned.len() + dist.halo.len()];
    let mut workspace = match dist.prepare(grid, nthreads) {
        Ok(workspace) => workspace,
        Err(_) => return false,
    };
    if action(&mut u, &mut v, &mut workspace, nthreads).is_err() {
        return false;
    }
    let owned_matches = dist.owned.iter().enumerate().all(|(slot, &global)| {
        let want = 1.0 + serial[global];
        let scale = 1.0_f64.max(want.abs());
        (v[slot] - want).abs() <= 1e-7 * scale
    });
    let halo_kept = v.iter().skip(dist.owned.len()).all(|value| *value == 1.0);
    let timing = workspace.timing;
    let timing_counted = timing.calls == 1
        && timing.compute >= 0.0
        && timing.exchange >= 0.0
        && timing.total >= timing.compute + timing.exchange;
    owned_matches && halo_kept && timing_counted
}

fn lists_are_exchanged_and_checked(ctx: &Context, grid: &Grid) -> bool {
    let connected = Distribution::connect(ctx, grid);
    let built = Distribution::new(grid, ctx.rank(), ctx.size()).unwrap();
    let mut ok = connected.is_ok_and(|dist| dist.owned == built.owned && dist.halo == built.halo);

    let mut wrong = Distribution::new(grid, ctx.rank(), ctx.size()).unwrap();
    if let Some(left) = wrong.from_left.as_mut() {
        left.global.pop();
    }
    let rejected = wrong.exchange_lists(ctx);
    ok &= if ctx.size() > 1 {
        rejected.is_err()
    } else {
        rejected.is_ok()
    };
    ctx.allreduce_sum(if ok { 0.0 } else { 1.0 }) == 0.0
}

fn timing_accumulates_and_takes_the_slowest_rank(ctx: &Context, grid: &Grid) -> bool {
    let dist = Distribution::new(grid, ctx.rank(), ctx.size()).unwrap();
    let table = dist.local_of_global(grid.n_dofs()).unwrap();
    let mut workspace = dist.prepare(grid, 2).unwrap();
    let mut u = vec![1.0; dist.owned.len() + dist.halo.len()];
    let mut v = vec![0.0; u.len()];
    let mut ok = workspace.timing == ActionTiming::default();
    for _ in 0..2 {
        ok &= dist
            .distributed_bending(
                &mut LocalMultiply {
                    ctx,
                    grid,
                    local_of_global: &table,
                    u: &mut u,
                    v: &mut v,
                    workspace: &mut workspace,
                    nthreads: 2,
                },
                Bending {
                    flexural: 1.0,
                    nu: 0.3,
                },
            )
            .is_ok();
    }
    let local = workspace.timing;
    let slowest = local.max_over_ranks(ctx);
    ok &= local.calls == 2 && slowest.calls == 2;
    ok &= slowest.compute >= local.compute
        && slowest.exchange >= local.exchange
        && slowest.total >= local.total;
    ctx.allreduce_sum(if ok { 0.0 } else { 1.0 }) == 0.0
}
