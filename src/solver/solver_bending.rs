//! Статическое решение первого этапа.
//!
//! След шарнира равен нулю, нагрузка — постоянная `q` из [`Data`],
//! краевых моментов нет.

use crate::parallel::ParallelContext;
use std::time::Instant;

use crate::ElementalFormsOfLoadAndSupport::bc::hinge_mask;
use crate::ElementalFormsOfLoadAndSupport::free::{apply_free, free_diagonal, reduced_rhs};
use crate::ElementalFormsOfLoadAndSupport::load::assemble_load;
use crate::ElementalFormsOfLoadAndSupport::reactions::reactions;
use crate::ReductionAndSolution::moments::BFSbasis;
use crate::ReductionAndSolution::pcg::pcg_in_pool;
use crate::data::Data;
use crate::errors::{ProjectError, ProjectResult};

/// Поля, сохранённые после одного статического расчёта.
pub struct Solution {
    /// Полный прогиб. На закреплённых степенях свободы стоит след шарнира.
    pub displacement: Vec<f64>,
    /// \((M_x, M_y, M_{xy})\) в центре каждого прямоугольника, индекс `i + n_x * j`.
    pub moments: Vec<[f64; 3]>,
    /// Полная невязка \(Kd - f\), включая реакции опор.
    pub reactions: Vec<f64>,
    /// \(\|(Kd - f)_f\|_2\), заново посчитанная исходным оператором.
    pub residual: f64,
    pub seconds: f64,
    pub iterations: usize,
}

/// solve(data, nthreads) -> Result<Solution, ProjectError>
///
/// Статическое решение при шарнире: прогиб, моменты, реакции и невязка на свободных номерах.
///
/// # Arguments
/// - `data`: безразмерные пластина, подушка и постоянное давление.
/// - `nthreads`: число рабочих потоков Rayon. Не меньше 1.
///
/// # Description
/// След шарнира равен нулю. Нагрузка — постоянная `q` из `data`.
/// Свободная система `K_ff d_f = f_f` решается методом сопряжённых
/// градиентов с предобусловливателем Якоби. Диагональ — диагональ того же
/// свободного блока. Затем моменты восстанавливаются в центре каждого
/// прямоугольника, а полная невязка `K d - f` сохраняется как вектор реакций.
///
/// # Returns
/// - `displacement`: полный вектор. На закреплённых степенях свободы остаётся нуль.
/// - `moments`: `(M_x, M_y, M_xy)` в центре каждого элемента.
/// - `reactions`: полная невязка, включая реакции опор.
/// - `residual`: норма свободной части этой невязки.
/// - `seconds`: время, потраченное на решение.
/// - `iterations`: число итераций метода сопряжённых градиентов.
///
/// # Example
/// ```
/// use plate_bending::data::Data;
/// use plate_bending::solver::solve;
///
/// let data = Data::stage_one().unwrap();
/// let solution = solve(&data, 1).unwrap();
/// assert!(solution.residual < 1e-8);
/// ```
pub fn solve(data: &Data, nthreads: usize) -> ProjectResult<Solution> {
    let pool = ParallelContext::new(nthreads)?;
    pool.install(|| solve_in_pool(data, &pool))
}

fn solve_in_pool(data: &Data, pool: &ParallelContext) -> ProjectResult<Solution> {
    let nthreads = pool.nthreads();
    let started = Instant::now();
    let grid = data.grid();
    let mask = hinge_mask(grid);
    let flexural = data.flexural();
    let nu = data.nu();
    let ks = data.ks();
    let pillow = data.pillow();

    let mut f_full = vec![0.0; grid.n_dofs()];
    let q = data.q();
    // q is a scalar here, not a function
    assemble_load(grid, data.load(), move |_, _| q, &mut f_full)?;

    let rhs = reduced_rhs(grid, flexural, nu, ks, pillow, &mask, &f_full, nthreads)?;
    let diag = free_diagonal(grid, flexural, nu, ks, pillow, &mask, nthreads)?;
    if diag.iter().any(|value| !value.is_finite() || *value <= 0.0) {
        return Err(ProjectError::Numerical(
            "Diagonal on free degrees of freedom must be positive".into(),
        ));
    }

    let mut x = vec![0.0; mask.free.len()];
    let info = pcg_in_pool(
        &|residual, z| {
            for (zi, (&ri, &aii)) in z.iter_mut().zip(residual.iter().zip(diag.iter())) {
                *zi = ri / aii;
            }
            Ok(())
        },
        &|x_short, y_short| {
            apply_free(
                grid, flexural, nu, ks, pillow, &mask, x_short, y_short, nthreads,
            )
        },
        &mut x,
        &rhs,
        pool,
    )?;

    let displacement = mask.expand(&x)?;
    let reactions = reactions(
        grid,
        flexural,
        nu,
        ks,
        pillow,
        &displacement,
        &f_full,
        nthreads,
    )?;
    let free_residual: Vec<f64> = mask.free.iter().map(|&index| reactions[index]).collect();
    let residual = pool.norm(&free_residual)?;
    let moments = element_moments(data, &displacement)?;

    Ok(Solution {
        displacement,
        moments,
        reactions,
        residual,
        seconds: started.elapsed().as_secs_f64(),
        iterations: info.iterations,
    })
}

/// Моменты в центрах прямоугольников по найденному элементному полю.
fn element_moments(data: &Data, displacement: &[f64]) -> ProjectResult<Vec<[f64; 3]>> {
    let grid = data.grid();
    let basis = BFSbasis::new();
    let mut moments = Vec::with_capacity(grid.n_x() * grid.n_y());
    for j in 0..grid.n_y() {
        for i in 0..grid.n_x() {
            let dofs = grid.element_dofs(i, j)?;
            let mut local = [0.0; 16];
            for (k, &index) in dofs.iter().enumerate() {
                local[k] = displacement[index];
            }
            moments.push(basis.get_moments(
                &local,
                grid.h_xi(i)?,
                grid.h_yi(j)?,
                0.5,
                0.5,
                data.flexural(),
                data.nu(),
            )?);
        }
    }
    Ok(moments)
}

#[cfg(test)]
mod tests {
    use super::solve;
    use crate::data::Data;

    #[test]
    fn stage_one_meets_the_hinge_and_the_tolerance() {
        let data = Data::stage_one().unwrap();
        let solution = solve(&data, 1).unwrap();
        let grid = data.grid();

        assert_eq!(solution.displacement.len(), grid.n_dofs());
        assert_eq!(solution.reactions.len(), grid.n_dofs());
        assert_eq!(solution.moments.len(), grid.n_x() * grid.n_y());
        assert!(solution.residual < 1e-8, "residual {}", solution.residual);
        assert!(solution.seconds >= 0.0);
        assert!(solution.iterations > 0);

        let nx = grid.x_lines().len();
        let ny = grid.y_lines().len();
        for j in 0..ny {
            for i in 0..nx {
                let [w, wx, wy, _] = grid.node_dofs(i, j).unwrap();
                let on_left_or_right = i == 0 || i + 1 == nx;
                let on_bottom_or_top = j == 0 || j + 1 == ny;
                if on_left_or_right || on_bottom_or_top {
                    assert!(solution.displacement[w].abs() < 1e-14);
                }
                if on_bottom_or_top {
                    assert!(solution.displacement[wx].abs() < 1e-14);
                }
                if on_left_or_right {
                    assert!(solution.displacement[wy].abs() < 1e-14);
                }
            }
        }

        let center = grid.node_dofs(2, 2).unwrap()[0];
        assert!(solution.displacement[center] > 0.0);
        assert!(
            solution
                .moments
                .iter()
                .flatten()
                .all(|value| value.is_finite())
        );
    }

    #[test]
    fn one_thread_matches_several_threads() {
        let data = Data::stage_one().unwrap();
        let one = solve(&data, 1).unwrap();
        let many = solve(&data, 4).unwrap();
        let scale = one
            .displacement
            .iter()
            .chain(many.displacement.iter())
            .map(|value| value.abs())
            .fold(1.0, f64::max);
        for (i, (left, right)) in one.displacement.iter().zip(&many.displacement).enumerate() {
            assert!(
                (left - right).abs() / scale < 1e-7,
                "dof {i}: {left} vs {right}"
            );
        }
        assert!(many.residual < 1e-8);
    }

    #[test]
    fn zero_threads_are_rejected() {
        let data = Data::stage_one().unwrap();
        assert!(solve(&data, 0).is_err());
    }
}
