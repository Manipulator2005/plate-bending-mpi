//! Full stiffness `K = K_bending + K_pillow`: action and diagonal.
//!
//! Combines bending (`crate::BfsAndGeometry::bending`) and the pillow
//! (`crate::ElementalFormsOfLoadAndSupport::support`) in one operation `apply_k`.
//! It also assembles the full diagonal for the preconditioner.
//!
//! `bending_action` and `support_action` only add into their vectors.
//! `apply_k` and `apply_k_diagonal` clear the output vector before assembly.

use crate::BfsAndGeometry::bending::{bending_action, bending_diagonal};
use crate::data::Patch;
use crate::errors::{ProjectError, ProjectResult};
use crate::grid::Grid;
use crate::ElementalFormsOfLoadAndSupport::support::{support_action, support_diagonal};

/// apply_k(grid, d, nu, ks, pillow, u, v, nthreads) -> Result<(), ProjectError>
///
/// Apply the full stiffness `K = K_bending + K_pillow` to `u`.
///
/// # Arguments
/// - `grid`: Tensor grid.
/// - `d`: Flexural rigidity.
/// - `nu`: Poisson ratio.
/// - `ks`: Pillow coefficient. A zero value omits the pillow.
/// - `pillow`: Rectangle of the pillow.
/// - `u`: Global displacement, length `grid.n_dofs()`.
/// - `v`: Global force of the same length. It is overwritten.
/// - `nthreads`: Number of Rayon chunks. Must be at least 1.
///
/// # Description
/// `v` is cleared and then receives the bending product and the pillow
/// product. Both products visit every owned rectangle of the whole grid.
/// This is the operator used by the static solve before the hinge
/// reduction.
///
/// # Returns
/// - `()`: `v` holds `K u`. An error is returned when a vector length
///   does not match the grid.
///
/// # Example
/// ```
/// use plate_bending::ElementalFormsOfLoadAndSupport::operator::apply_k;
/// use plate_bending::data::Data;
///
/// let data = Data::stage_one().unwrap();
/// let n = data.grid().n_dofs();
/// let u = vec![0.0; n];
/// let mut v = vec![1.0; n];
/// apply_k(
///     data.grid(),
///     data.flexural(),
///     data.nu(),
///     data.ks(),
///     data.pillow(),
///     &u,
///     &mut v,
///     1,
/// )
/// .unwrap();
/// assert!(v.iter().all(|value| *value == 0.0));
/// ```
pub fn apply_k(
    grid: &Grid,
    d: f64,
    nu: f64,
    ks: f64,
    pillow: Patch,
    u: &[f64],
    v: &mut [f64],
    nthreads: usize,
) -> ProjectResult<()> {
    let expected = grid.n_dofs();
    if u.len() != expected {
        return Err(ProjectError::InvalidArgs(format!(
            "вектор u имеет длину {}, ожидалось {expected} (n_dofs)", u.len()
        )));
    }
    if v.len() != expected {
        return Err(ProjectError::InvalidArgs(format!(
            "вектор v имеет длину {}, ожидалось {expected} (n_dofs)", v.len()
        )));
    }
    v.fill(0.0);
    bending_action(grid, d, nu, u, v, nthreads)?;
    support_action(grid, pillow, ks, u, v)?;
    Ok(())
}

/// Assemble the full diagonal `K = K_bending + K_pillow`.
///
/// The solver uses the diagonal as the simplest preconditioner.
/// `diag` is overwritten rather than incremented.
pub fn apply_k_diagonal(
    grid: &Grid,
    d: f64,
    nu: f64,
    ks: f64,
    pillow: Patch,
    diag: &mut [f64],
    nthreads: usize,
) -> ProjectResult<()> {
    let expected = grid.n_dofs();
    if diag.len() != expected {
        return Err(ProjectError::InvalidArgs(format!(
            "вектор diag имеет длину {}, ожидалось {expected} (n_dofs)", 
            diag.len()
        )));
    }
    diag.fill(0.0);
    bending_diagonal(grid, d, nu, diag, nthreads)?;
    support_diagonal(grid, pillow, ks, diag)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{apply_k, apply_k_diagonal};
    use crate::data::Data;
    use crate::ElementalFormsOfLoadAndSupport::load::assemble_load;

    #[test]
    fn apply_k_of_flat_lift_equals_pillow_contribution() {
        let data = Data::stage_one().expect("данные первого опыта");
        let grid = data.grid();
        let n = grid.n_dofs();

        let mut u = vec![0.0_f64; n];
        for idx in (0..n).step_by(4) {
            u[idx] = 1.0;
        }

        let mut v = vec![0.0_f64; n];
        apply_k(
            grid, data.flexural(), data.nu(), data.ks(), data.pillow(),
            &u, &mut v, 1,
        )
        .expect("apply_k на плоском поле");

        let mut f = vec![0.0_f64; n];
        assemble_load(grid, data.pillow(), |_, _| 1.0, &mut f)
            .expect("сборка силы на подушке");

        let mut max_diff = 0.0_f64;
        let mut max_v = 0.0_f64;
        for idx in 0..n {
            let diff = (v[idx] - data.ks() * f[idx]).abs();
            if diff > max_diff {
                max_diff = diff;
            }
            if v[idx].abs() > max_v {
                max_v = v[idx].abs();
            }
        }
        assert!(max_v > 1e-3);
        assert!(max_diff < 1e-12, "макс. отклонение от ks·f = {max_diff}");
    }

    #[test]
    fn apply_k_overwrites_output_vector() {
        let data = Data::stage_one().unwrap();
        let grid = data.grid();
        let n = grid.n_dofs();
        let u: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.13).sin()).collect();

        let mut clean = vec![0.0_f64; n];
        apply_k(grid, data.flexural(), data.nu(), data.ks(), data.pillow(),
                &u, &mut clean, 1).unwrap();

        let mut dirty = vec![42.0_f64; n];
        apply_k(grid, data.flexural(), data.nu(), data.ks(), data.pillow(),
                &u, &mut dirty, 1).unwrap();

        for idx in 0..n {
            assert!((clean[idx] - dirty[idx]).abs() < 1e-14);
        }
    }

    #[test]
    fn apply_k_is_symmetric() {
        let data = Data::stage_one().unwrap();
        let grid = data.grid();
        let n = grid.n_dofs();

        let u: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.41).sin()).collect();
        let w: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.17).cos()).collect();

        let mut ku = vec![0.0_f64; n];
        let mut kw = vec![0.0_f64; n];
        apply_k(grid, data.flexural(), data.nu(), data.ks(), data.pillow(),
                &u, &mut ku, 1).unwrap();
        apply_k(grid, data.flexural(), data.nu(), data.ks(), data.pillow(),
                &w, &mut kw, 1).unwrap();

        let lhs: f64 = u.iter().zip(kw.iter()).map(|(a, b)| a * b).sum();
        let rhs: f64 = w.iter().zip(ku.iter()).map(|(a, b)| a * b).sum();
        let norm = lhs.abs().max(rhs.abs()).max(1.0);
        assert!((lhs - rhs).abs() / norm < 1e-10);
    }

    #[test]
    fn apply_k_diagonal_is_positive() {
        let data = Data::stage_one().unwrap();
        let grid = data.grid();
        let mut diag = vec![0.0_f64; grid.n_dofs()];
        apply_k_diagonal(grid, data.flexural(), data.nu(), data.ks(),
                         data.pillow(), &mut diag, 1).unwrap();
        for (idx, value) in diag.iter().enumerate() {
            assert!(*value > 0.0, "диагональ в {idx} = {value}");
        }
    }

    #[test]
    fn apply_k_diagonal_overwrites_output_vector() {
        let data = Data::stage_one().unwrap();
        let grid = data.grid();
        let n = grid.n_dofs();

        let mut clean = vec![0.0_f64; n];
        apply_k_diagonal(grid, data.flexural(), data.nu(), data.ks(),
                         data.pillow(), &mut clean, 1).unwrap();

        let mut dirty = vec![42.0_f64; n];
        apply_k_diagonal(grid, data.flexural(), data.nu(), data.ks(),
                         data.pillow(), &mut dirty, 1).unwrap();
        for idx in 0..n {
            assert!((clean[idx] - dirty[idx]).abs() < 1e-14);
        }
    }

    #[test]
    fn zero_ks_equals_bare_bending() {
        let data = Data::stage_one().unwrap();
        let grid = data.grid();
        let n = grid.n_dofs();
        let u: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.29).sin()).collect();

        let mut full = vec![0.0_f64; n];
        apply_k(grid, data.flexural(), data.nu(), 0.0, data.pillow(),
                &u, &mut full, 1).unwrap();

        let mut pure = vec![0.0_f64; n];
        crate::BfsAndGeometry::bending::bending_action(grid, data.flexural(), data.nu(),
                                       &u, &mut pure, 1).unwrap();

        for idx in 0..n {
            assert!((full[idx] - pure[idx]).abs() < 1e-14);
        }
    }

    #[test]
    fn wrong_vector_lengths_are_rejected() {
        let data = Data::stage_one().unwrap();
        let grid = data.grid();
        let u_short = vec![0.0_f64; 10];
        let u_ok = vec![0.0_f64; grid.n_dofs()];
        let mut v_ok = vec![0.0_f64; grid.n_dofs()];
        let mut v_short = vec![0.0_f64; 10];
        let mut diag_short = vec![0.0_f64; 10];

        assert!(apply_k(grid, 1.0, 0.3, 0.0, data.pillow(),
                        &u_short, &mut v_ok, 1).is_err());
        assert!(apply_k(grid, 1.0, 0.3, 0.0, data.pillow(),
                        &u_ok, &mut v_short, 1).is_err());
        assert!(apply_k_diagonal(grid, 1.0, 0.3, 0.0, data.pillow(),
                                 &mut diag_short, 1).is_err());
    }
}
