//! Один ранг воспроизводит последовательное статическое решение.
//!
//! `MPI_Init` допускается один раз на процесс, поэтому тест живёт в своём бинарнике.

use plate_bending::BfsAndGeometry::bending::bending_element;
use plate_bending::DistributedOperatorsAndCheckpoint::{OwnedFree, PcgWorkspace, StripExchange};
use plate_bending::ElementalFormsOfLoadAndSupport::bc::hinge_mask;
use plate_bending::ElementalFormsOfLoadAndSupport::free::{free_diagonal, reduced_rhs};
use plate_bending::ElementalFormsOfLoadAndSupport::load::assemble_load;
use plate_bending::ElementalFormsOfLoadAndSupport::operator::Stiffness;
use plate_bending::data::Data;
use plate_bending::grid::Grid;
use plate_bending::mpi::Context;
use plate_bending::solver::{OwnedSystem, solve, solve_owned};
use plate_bending::tmp::forms::element_support_action;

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
    let stiffness = Stiffness::from_data(&data);
    let flexural = stiffness.bending.flexural;
    let nu = stiffness.bending.nu;
    let ks = stiffness.ks;

    let mut load = vec![0.0; grid.n_dofs()];
    let q = data.q();
    assemble_load(grid, data.load(), move |_, _| q, &mut load).unwrap();
    let rhs = reduced_rhs(grid, stiffness, &mask, &load, 1).unwrap();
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
    let diag_free = free_diagonal(grid, stiffness, &mask, 1).unwrap();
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
        &mut OwnedSystem {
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
            &mut OwnedSystem {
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
