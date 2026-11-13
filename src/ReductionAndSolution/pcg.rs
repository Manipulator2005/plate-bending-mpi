//! Preconditioned conjugate gradients.
//!
//! The module solves a symmetric positive definite system `A x = b`.
//! The caller supplies the preconditioner and the matrix action.

use crate::errors::ProjectError;
use crate::errors::ProjectResult;
use crate::ReductionAndSolution::reduction::{axpy, dot, norm};
use rayon::prelude::*;

/// Absolute part of the stopping test for dimensionless checks.
const ABS_TOL: f64 = 1e-10;
/// Relative part of the stopping test, multiplied by `||b||`.
const REL_TOL: f64 = 1e-8;
/// Iteration limit for conjugate gradients. Reaching it is a failure.
const MAX_ITER: usize = 10_000;
/// `p'Ap` at or below `64 eps ||p|| ||Ap||` is treated as a numerical breakdown.
/// The same factor appears in the FGMRES direction test.
const CURVATURE_FACTOR: f64 = 64.0;

#[derive(Debug, Clone, Copy, PartialEq, PartialOrd)]
pub struct PcgInfo {
    /// Number of iterations performed in PCG.
    pub iterations: usize,
    /// Real residual, `||b - Ax||`, at the end of the iteration.
    pub residual: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StopStatus {
    Success,
    Continue,
}

/// Compute real residual. The function is needed for tests.
pub fn compute_residual(
    operator: &dyn Fn(&[f64], &mut [f64]) -> ProjectResult<()>,
    x: &[f64],
    b: &[f64],
    residual: &mut [f64],
) -> ProjectResult<()> {
    operator(x, residual)?;
    residual
        .iter_mut()
        .zip(b.iter())
        .for_each(|(a, b)| *a = *b - *a);
    Ok(())
}

/// True residual `||b - Ax||`: success, continue, or a hard failure.
pub fn stop_check(
    residual_norm: f64,
    rhs_norm: f64,
    iterations: usize,
) -> ProjectResult<StopStatus> {
    if !residual_norm.is_finite() {
        return Err(ProjectError::Numerical(
            "Infinite residual norm in PCG".into(),
        ));
    }
    if residual_norm <= ABS_TOL + REL_TOL * rhs_norm {
        return Ok(StopStatus::Success);
    }
    if iterations >= MAX_ITER {
        return Err(ProjectError::OutOfIterations(format!(
            "residual norm is still huge after {iterations} iterations"
        )));
    }
    Ok(StopStatus::Continue)
}

/// pcg_solve(prec, operator, x, b, nthreads) -> Result<PcgInfo, ProjectError>
///
/// Preconditioned conjugate gradients for a symmetric positive definite system.
///
/// # Arguments
/// - `prec`: Preconditioner. It overwrites its second argument with `P^{-1} r`.
/// - `operator`: Matrix action. It overwrites its second argument with `A x`.
/// - `x`: Solution vector. The iteration starts from its current contents.
/// - `b`: Right-hand side. Its length must equal `x.len()`.
/// - `nthreads`: Number of threads used by the dot products. Must be at least 1.
///
/// # Description
/// The method solves `A x = b` for a symmetric positive definite `A`.
/// Each iteration computes `alpha = (r^T z) / (p^T A p)`, updates `x` and
/// the recurrent residual, and builds the next direction. The true residual
/// `b - A x` is recomputed before the first direction and before a successful
/// return. The iteration stops when
/// `||b - A x|| <= 1e-10 + 1e-8 ||b||`.
/// A non-positive curvature `p^T A p`, a non-finite value, or 10000
/// iterations without that tolerance is an error.
///
/// # Returns
/// - `iterations`: Number of directions that were accepted.
/// - `residual`: Norm of the true residual `||b - A x||`.
///
/// The solution itself is written into `x`.
///
/// # Example
/// ```
/// use plate_bending::ReductionAndSolution::pcg::pcg_solve;
///
/// let matrix = [[4.0, 1.0], [1.0, 3.0]];
/// let b = [1.0, 2.0];
/// let mut x = [0.0, 0.0];
/// let result = pcg_solve(
///     &|residual, z| {
///         z.copy_from_slice(residual);
///         Ok(())
///     },
///     &|x, y| {
///         y[0] = matrix[0][0] * x[0] + matrix[0][1] * x[1];
///         y[1] = matrix[1][0] * x[0] + matrix[1][1] * x[1];
///         Ok(())
///     },
///     &mut x,
///     &b,
///     1,
/// )
/// .unwrap();
/// assert!(result.residual < 1e-7);
/// ```
pub fn pcg_solve(
    prec: &dyn Fn(&[f64], &mut [f64]) -> ProjectResult<()>,
    operator: &dyn Fn(&[f64], &mut [f64]) -> ProjectResult<()>,
    x: &mut [f64],
    b: &[f64],
    nthreads: usize,
) -> ProjectResult<PcgInfo> {
    if x.len() != b.len() {
        return Err(ProjectError::DimensionMismatch(
            "Vectors' sizes are not equal in pcg_solve".into(),
        ));
    }
    if nthreads == 0 {
        return Err(ProjectError::InvalidArgs(
            "pcg_solve needs at least one thread".into(),
        ));
    }
    let mut iter_num = 0 as usize;
    // allocations before hot-cycle
    let mut residual = vec![0.0; x.len()];
    let mut z = vec![0.0; x.len()];
    let mut p = vec![0.0; x.len()];
    let mut ap = vec![0.0; x.len()];
    // initializing vectors
    compute_residual(&operator, x, b, &mut residual)?;
    let b_norm = norm(b, nthreads)?;
    prec(&residual, &mut z)?;
    p = z.clone();
    let mut r_norm;
    loop {
        // stop checks
        if iter_num >= MAX_ITER {
            compute_residual(operator, x, b, &mut ap)?;
            r_norm = norm(&ap, nthreads)?;
            if stop_check(r_norm, b_norm, iter_num)? == StopStatus::Success {
                break;
            }
        }
        r_norm = norm(&residual, nthreads)?;
        if r_norm <= ABS_TOL + REL_TOL * b_norm {
            compute_residual(operator, x, b, &mut ap)?;
            r_norm = norm(&ap, nthreads)?;
            match stop_check(r_norm, b_norm, iter_num)? {
                StopStatus::Success => break,
                StopStatus::Continue => {
                    residual.copy_from_slice(&ap);
                    prec(&residual, &mut z)?;
                    p = z.clone();
                    continue;
                }
            }
        } else if !r_norm.is_finite() {
            return Err(ProjectError::Numerical(
                "Infinite residual norm in PCG".into(),
            ));
        }
        operator(&p, &mut ap)?;
        let delta = dot(&p, &ap, nthreads)?;
        if !delta.is_finite()
            || delta <= CURVATURE_FACTOR * f64::EPSILON * norm(&p, nthreads)? * norm(&ap, nthreads)?
        {
            compute_residual(operator, x, b, &mut residual)?;
            r_norm = norm(&residual, nthreads)?;
            if stop_check(r_norm, b_norm, iter_num)? != StopStatus::Success {
                return Err(ProjectError::Numerical(
                    "nonpositive curvature p'Ap in conjugate gradients".into(),
                ));
            }
            break;
        }
        // main part of PCG
        iter_num += 1;

        // r'z to store
        let denom_for_beta = dot(&residual, &z, nthreads)?;
        if !denom_for_beta.is_finite() || denom_for_beta <= 0.0 {
            return Err(ProjectError::Numerical(
                "nonpositive r'z in conjugate gradients".into(),
            ));
        }
        let alpha = denom_for_beta / delta;
        if !alpha.is_finite() {
            return Err(ProjectError::Numerical(
                "non-finite step length in conjugate gradients".into(),
            ));
        }
        // x = x + alpha * p
        axpy(&p, x, alpha, nthreads)?;
        // r = r - alpha * Ap
        axpy(&ap, &mut residual, -alpha, nthreads)?;
        prec(&residual, &mut z)?;
        let beta = dot(&residual, &z, nthreads)? / denom_for_beta;
        if !beta.is_finite() {
            return Err(ProjectError::Numerical(
                "non-finite direction coefficient in conjugate gradients".into(),
            ));
        }
        // p = z + beta * p
        p.par_iter_mut().for_each(|a| *a *= beta);
        p = z.par_iter().zip(p.par_iter()).map(|(a, b)| a + b).collect();
    }

    Ok(PcgInfo {
        iterations: iter_num,
        residual: r_norm,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn diagonal_system_reaches_the_known_solution() {
        let diag = [2.0, 4.0, 8.0];
        let rhs = [2.0, 8.0, 24.0];
        let mut x = [0.0; 3];
        let info = pcg_solve(
            &|r, z| {
                for i in 0..diag.len() {
                    z[i] = r[i] / diag[i];
                }
                Ok(())
            },
            &|v, av| {
                for i in 0..diag.len() {
                    av[i] = diag[i] * v[i];
                }
                Ok(())
            },
            &mut x,
            &rhs,
            2,
        )
        .unwrap();

        assert!((x[0] - 1.0).abs() < 1e-8);
        assert!((x[1] - 2.0).abs() < 1e-8);
        assert!((x[2] - 3.0).abs() < 1e-8);
        let rhs_norm = (rhs[0].powi(2) + rhs[1].powi(2) + rhs[2].powi(2)).sqrt();
        assert!(info.residual <= ABS_TOL + REL_TOL * rhs_norm);
    }

    #[test]
    fn zero_right_hand_side_with_zero_guess_stops_immediately() {
        let mut x = [0.0; 2];
        let info = pcg_solve(
            &|r, z| {
                z.copy_from_slice(r);
                Ok(())
            },
            &|v, av| {
                av.copy_from_slice(v);
                Ok(())
            },
            &mut x,
            &[0.0, 0.0],
            1,
        )
        .unwrap();
        assert_eq!(info.iterations, 0);
        assert_eq!(x, [0.0, 0.0]);
    }

    #[test]
    fn negative_definite_operator_is_a_numerical_failure() {
        let mut x = [0.0; 1];
        let error = pcg_solve(
            &|r, z| {
                z[0] = r[0];
                Ok(())
            },
            &|v, av| {
                av[0] = -v[0];
                Ok(())
            },
            &mut x,
            &[1.0],
            1,
        );
        assert!(matches!(error, Err(ProjectError::Numerical(_))));
    }

    #[test]
    fn stop_check_accepts_a_residual_inside_the_tolerance() {
        assert_eq!(stop_check(1e-12, 1.0, 0).unwrap(), StopStatus::Success);
        assert_eq!(stop_check(1.0, 1.0, 3).unwrap(), StopStatus::Continue);
        assert!(matches!(
            stop_check(1.0, 1.0, MAX_ITER),
            Err(ProjectError::OutOfIterations(_))
        ));
        assert!(matches!(
            stop_check(f64::NAN, 1.0, 0),
            Err(ProjectError::Numerical(_))
        ));
    }
}
