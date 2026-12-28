//! Сравнение с последовательной сборкой. Запускать один и тот же тестовый
//! бинарник через mpirun -n 2, 3 и 5 (стык, неравные полосы, пустой ранг).

use plate_bending::BfsAndGeometry::bending::element_bending_action;
use plate_bending::DistributedOperatorsAndCheckpoint::{
    OwnedFree, PcgWorkspace, StripExchange, agree_result,
};
use plate_bending::ElementalFormsOfLoadAndSupport::bc::hinge_mask;
use plate_bending::ReductionAndSolution::pcg::pcg_solve;
use plate_bending::ViscousFormAndNuma::viscous::{Rectangle, element_viscous_action};
use plate_bending::data::Data;
use plate_bending::errors::ProjectResult;
use plate_bending::grid::Grid;
use plate_bending::mpi::Context;
use plate_bending::parallel::ParallelContext;
use plate_bending::solver::{jacobi, solve_owned};
use plate_bending::tmp::forms::{element_mass_action, element_support_action};
use plate_bending::tmp::newmark::system_factors;

type Element<'a> = dyn Fn(&Grid, usize, usize, &[f64; 16]) -> ProjectResult<[f64; 16]> + Sync + 'a;

/// Эталон использует только глобальные номера, без полос и обменов.
fn serial(grid: &Grid, op: &Element<'_>, x: &[f64]) -> ProjectResult<Vec<f64>> {
    let mut y = vec![0.0; grid.n_dofs()];
    for j in 0..grid.n_y() {
        for i in 0..grid.n_x() {
            let dofs = grid.element_dofs(i, j)?;
            let force = op(grid, i, j, &dofs.map(|g| x[g]))?;
            for (g, value) in dofs.into_iter().zip(force) {
                y[g] += value;
            }
        }
    }
    Ok(y)
}

/// Перечисляем ожидаемые номера независимо от локальной индексации оператора.
/// Стык принадлежит левому рангу, лишние столбцы достаются первым рангам.
fn owned_indices(grid: &Grid, ctx: &Context) -> Vec<usize> {
    let (rank, size) = (ctx.rank() as usize, ctx.size() as usize);
    let boundary = |r: usize| r * (grid.n_x() / size) + r.min(grid.n_x() % size);
    let first = boundary(rank) + usize::from(rank > 0);
    let last = boundary(rank + 1);
    let mut owned = Vec::new();
    for j in 0..=grid.n_y() {
        for i in first..=last {
            owned.extend(grid.node_dofs(i, j).unwrap());
        }
    }
    owned
}

fn compare(ctx: &Context, name: &str, indices: &[usize], actual: &[f64], expected: &[f64]) {
    let mismatch = indices.iter().zip(actual).find(|&(&g, &value)| {
        !value.is_finite()
            || !expected[g].is_finite()
            || (value - expected[g]).abs() > 1e-12 * (1.0 + expected[g].abs())
    });
    if let Some((&g, value)) = mismatch {
        eprintln!(
            "ранг {}, {name}, dof {g}: MPI {value}, эталон {}",
            ctx.rank(),
            expected[g]
        );
    }
    // Все ранги завершают проверку вместе до следующего вызова apply.
    assert_eq!(
        ctx.allreduce_sum(f64::from(
            indices.len() != actual.len() || mismatch.is_some()
        )),
        0.0,
        "{name}"
    );
}

#[test]
fn distributed_operators_jacobi_and_pcg_match_serial() -> ProjectResult<()> {
    let ctx = Context::initialize().unwrap();
    let initial = Data::stage_one()?;
    let lx = initial.grid().lx();
    let data = Data::new(initial.grid().clone(), initial.parameters(), move |x, _| {
        0.02 * (1.0 + x / lx)
    })?;
    let grid = data.grid();
    let mask = hinge_mask(grid);
    let free = OwnedFree::new(grid, &ctx, &mask)?;
    let owned = owned_indices(grid, &ctx);
    let pool = agree_result(&ctx, ParallelContext::new(3))?;
    let mut exchange = StripExchange::new(&ctx, grid, &pool)?;

    let stiffness = |g: &Grid, i, j, u: &[f64; 16]| {
        let (hx, hy) = (g.h_xi(i)?, g.h_yi(j)?);
        let mut k = element_bending_action(hx, hy, data.flexural(), data.nu(), u)?;
        if data.on_pillow(i, j)? {
            let support = element_support_action(hx, hy, data.ks(), u)?;
            for (ki, extra) in k.iter_mut().zip(support) {
                *ki += extra;
            }
        }
        Ok(k)
    };
    let mass = |g: &Grid, i, j, u: &[f64; 16]| {
        element_mass_action(g.h_xi(i)?, g.h_yi(j)?, data.density(), u)
    };
    let damping = |g: &Grid, i, j, u: &[f64; 16]| {
        element_viscous_action(
            Rectangle::from_grid(g, i, j)?,
            &|x, _| 0.02 * (1.0 + x / lx),
            data.flexural(),
            data.nu(),
            u,
        )
    };
    let factors = system_factors(0.01)?;
    let step = |g: &Grid, i, j, u: &[f64; 16]| {
        let (m, c, k) = (
            mass(g, i, j, u)?,
            damping(g, i, j, u)?,
            stiffness(g, i, j, u)?,
        );
        Ok(std::array::from_fn(|r| {
            factors.mass * m[r] + factors.damping * c[r] + factors.stiffness * k[r]
        }))
    };

    // Разные значения компонент и знаки помогают обнаружить перестановку при обмене.
    let mut x: Vec<_> = (0..grid.n_dofs())
        .map(|g| ((37 * g + 11) % 101) as f64 / 50.0 - 1.0)
        .collect();
    let local: Vec<_> = owned.iter().map(|&g| x[g]).collect();
    let mut y = vec![f64::NAN; owned.len()];
    let cases: [(&str, &Element<'_>); 4] = [
        ("K", &stiffness),
        ("M", &mass),
        ("C", &damping),
        ("A", &step),
    ];
    for (name, op) in cases {
        let expected = serial(grid, op, &x)?;
        exchange.apply(op, grid, &ctx, &local, &mut y)?;
        compare(&ctx, name, &owned, &y, &expected);
    }

    // Для укороченной системы закреплённые компоненты входа равны нулю.
    for &g in &mask.fixed {
        x[g] = 0.0;
    }
    let expected = serial(grid, &step, &x)?;
    let indices: Vec<_> = owned.into_iter().filter(|&g| mask.is_free(g)).collect();
    let short: Vec<_> = indices.iter().map(|&g| x[g]).collect();
    let mut result = vec![f64::NAN; indices.len()];
    exchange.apply_free(&step, grid, &ctx, &free, &short, &mut result)?;
    compare(&ctx, "A_free", &indices, &result, &expected);

    for (name, op) in [("M", &mass as &Element<'_>), ("A", &step)] {
        // Эталонные столбцы получаем по одному из полных произведений B e_i.
        let mut columns = Vec::new();
        let mut basis = vec![0.0; grid.n_dofs()];
        let mut diagonal = vec![0.0; grid.n_dofs()];
        for &g in &mask.free {
            basis[g] = 1.0;
            let column = serial(grid, op, &basis)?;
            basis[g] = 0.0;
            diagonal[g] = column[g];
            columns.push(column);
        }
        // В MPI суммируются локальные диагонали, в том числе с двух сторон стыка.
        let diag = jacobi(&ctx, grid, &mut exchange, &free, &|grid, i, j, _| {
            let mut values = [0.0; 16];
            for (k, value) in values.iter_mut().enumerate() {
                let mut e = [0.0; 16];
                e[k] = 1.0;
                *value = op(grid, i, j, &e)?[k];
            }
            Ok(values)
        })?;
        compare(&ctx, &format!("diag({name})"), &indices, &diag, &diagonal);

        // Правая часть B x известна заранее, начальное приближение нулевое.
        let rhs = serial(grid, op, &x)?;
        let b: Vec<_> = mask.free.iter().map(|&g| rhs[g]).collect();
        let mut reference = vec![0.0; b.len()];
        pcg_solve(
            &|r, z| {
                for ((zi, ri), &g) in z.iter_mut().zip(r).zip(&mask.free) {
                    *zi = ri / diagonal[g];
                }
                Ok(())
            },
            &|u, v| {
                for (vi, &g) in v.iter_mut().zip(&mask.free) {
                    *vi = columns.iter().zip(u).map(|(col, ui)| col[g] * ui).sum();
                }
                Ok(())
            },
            &mut reference,
            &b,
            1,
        )?;
        let mut full = vec![0.0; grid.n_dofs()];
        for (&g, v) in mask.free.iter().zip(reference) {
            full[g] = v;
        }
        let local_b: Vec<_> = indices.iter().map(|&g| rhs[g]).collect();
        let mut solution = vec![0.0; free.len()];
        let info = solve_owned(
            &ctx,
            grid,
            &free,
            &mut exchange,
            op,
            &|r, z| {
                for ((zi, ri), d) in z.iter_mut().zip(r).zip(&diag) {
                    *zi = ri / d;
                }
                Ok(())
            },
            &mut solution,
            &local_b,
            &mut PcgWorkspace::new(free.len(), &pool),
            &pool,
        )?;
        // Независимо пересчитываем истинную невязку и ошибку решения.
        exchange.apply_free(op, grid, &ctx, &free, &solution, &mut result)?;
        let residual = ctx
            .allreduce_sum(
                result
                    .iter()
                    .zip(&local_b)
                    .map(|(a, b)| (a - b).powi(2))
                    .sum(),
            )
            .sqrt();
        let norm = |u: &[f64]| u.iter().map(|v| v * v).sum::<f64>().sqrt();
        assert!(
            residual <= 1e-10 + 1e-8 * norm(&b),
            "{name}: residual={residual}"
        );
        assert!((info.residual - residual).abs() < 1e-12);
        // Производные и прогиб имеют разные масштабы. Сравниваем решения
        // в норме диагонали Якоби, невязку выше — в обычной норме.
        for target in [&full, &x] {
            let scale = mask
                .free
                .iter()
                .map(|&g| diagonal[g] * target[g].powi(2))
                .sum::<f64>()
                .sqrt();
            let error = ctx
                .allreduce_sum(
                    indices
                        .iter()
                        .zip(&solution)
                        .map(|(&g, u)| diagonal[g] * (u - target[g]).powi(2))
                        .sum(),
                )
                .sqrt();
            assert!(
                error <= 1e-6 * scale,
                "{name}: relative error={}",
                error / scale
            );
        }
    }
    Ok(())
}
