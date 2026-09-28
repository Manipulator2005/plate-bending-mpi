use crate::errors::ProjectError;
use crate::errors::ProjectResult;
use crate::reduction::{axpy, dot, norm};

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

pub fn pcg_solve(
    prec: &dyn Fn(&[f64], &mut [f64]),
    operator: &dyn Fn(&[f64], &mut [f64]),
    x: &mut [f64],
    b: &[f64],
    nthreads: usize,
) -> ProjectResult<PcgInfo> {
    if x.len() != b.len() {
        return Err(ProjectError::DimensionMismatch(
            "Vectors' sizes are not equal in pcg_solve".into(),
        ));
    }

    Ok(PcgInfo {
        iterations: 0,
        residual: 0.0,
    })
}
