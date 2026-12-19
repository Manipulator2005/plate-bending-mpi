//! Распределённый предобусловленный метод сопряжённых градиентов.
//!
//! Каждый ранг хранит только свой кусок неизвестных и обновляет его
//! локально. Скалярные произведения и нормы суммируются по процессам:
//! у всех рангов одни и те же \(\alpha\), \(\beta\) и решение об останове.

use super::agree_result;
use crate::ReductionAndSolution::pcg::{PcgInfo, StopStatus, compute_residual, stop_check};
use crate::ReductionAndSolution::reduction::{axpy, dot};
use crate::errors::{ProjectError, ProjectResult};
use crate::mpi::Context;

/// Абсолютная часть критерия остановки.
const ABS_TOL: f64 = 1e-10;
/// Относительная часть критерия остановки, умножается на `||b||`.
const REL_TOL: f64 = 1e-8;
/// Предел итераций. Его достижение — отказ.
const MAX_ITER: usize = 10_000;
/// `p'Ap` не выше `64 eps ||p|| ||Ap||` считается численным срывом.
const CURVATURE_FACTOR: f64 = 64.0;

/// Рабочие векторы одного ранга для [`pcg_solve`].
///
/// Выделяются один раз на длину куска неизвестных и передаются в решатель
/// повторно, чтобы не аллоцировать на каждом вызове.
pub struct PcgWorkspace {
    residual: Vec<f64>,
    z: Vec<f64>,
    p: Vec<f64>,
    ap: Vec<f64>,
}

impl PcgWorkspace {
    /// Выделить буферы длины `n` — размера локального куска `x` и `b`.
    pub fn new(n: usize) -> Self {
        Self {
            residual: vec![0.0; n],
            z: vec![0.0; n],
            p: vec![0.0; n],
            ap: vec![0.0; n],
        }
    }

    pub fn len(&self) -> usize {
        self.residual.len()
    }
}

/// Скалярное произведение по всем рангам: сумма локальных вкладов.
fn global_dot(ctx: &Context, a: &[f64], b: &[f64], nthreads: usize) -> ProjectResult<f64> {
    let local = dot(a, b, nthreads)?;
    Ok(ctx.allreduce_sum(local))
}

/// Норма \(\ell_2\) по всем рангам.
fn global_norm(ctx: &Context, a: &[f64], nthreads: usize) -> ProjectResult<f64> {
    Ok(global_dot(ctx, a, a, nthreads)?.sqrt())
}

/// `y ← y + a x` на куске ранга.
///
/// Ранг без неизвестных пропускает вызов: `axpy` не принимает пустой срез.
/// В суммах по процессам такой ранг участвует нулём.
fn local_axpy(x: &[f64], y: &mut [f64], a: f64, nthreads: usize) -> ProjectResult<()> {
    if x.is_empty() && y.is_empty() {
        return Ok(());
    }
    axpy(x, y, a, nthreads)
}

/// `p ← z + β p` на куске ранга.
fn combine_direction(z: &[f64], p: &mut [f64], beta: f64) {
    for (pi, &zi) in p.iter_mut().zip(z.iter()) {
        *pi = zi + beta * *pi;
    }
}

/// pcg_solve(ctx, prec, operator, x, b, workspace, nthreads) -> Result<PcgInfo, ProjectError>
///
/// Распределённый предобусловленный метод сопряжённых градиентов.
///
/// # Arguments
/// - `ctx`: среда MPI. Все ранги входят в вызов вместе.
/// - `prec`: предобусловливатель на куске ранга. Пишет `P^{-1} r` во второй аргумент.
/// - `operator`: действие матрицы на куске ранга. Пишет `A x` во второй аргумент.
///   Обмен ореола, если нужен, делает сам оператор.
/// - `x`: кусок решения этого ранга. Итерация начинается с его текущего содержимого.
/// - `b`: кусок правой части. Длина совпадает с `x`.
/// - `workspace`: рабочие векторы длины `x.len()`, см. [`PcgWorkspace::new`].
/// - `nthreads`: число потоков локальных `dot`/`axpy`. Не меньше 1.
///
/// # Description
/// Векторы `x`, `r`, `z`, `p`, `Ap` обновляются только на своих неизвестных.
/// Произведения `r'z`, `p'Ap` и нормы считаются локально и суммируются
/// через `allreduce_sum`, поэтому \(\alpha\) и \(\beta\) одинаковы на всех рангах.
/// Останов — тот же, что у последовательного PCG:
/// `||b - A x|| <= 1e-10 + 1e-8 ||b||`.
///
/// # Returns
/// - `iterations`: число принятых направлений.
/// - `residual`: глобальная норма истинной невязки `||b - A x||`.
///
/// Решение остаётся в локальном `x` каждого ранга.
pub fn pcg_solve(
    ctx: &Context,
    prec: &dyn Fn(&[f64], &mut [f64]) -> ProjectResult<()>,
    operator: &dyn Fn(&[f64], &mut [f64]) -> ProjectResult<()>,
    x: &mut [f64],
    b: &[f64],
    workspace: &mut PcgWorkspace,
    nthreads: usize,
) -> ProjectResult<PcgInfo> {
    let ready = if x.len() != b.len() {
        Err(ProjectError::DimensionMismatch(
            "Vectors' sizes are not equal in distributed pcg_solve".into(),
        ))
    } else if workspace.len() != x.len() {
        Err(ProjectError::DimensionMismatch(format!(
            "distributed pcg workspace length {}, expected {}",
            workspace.len(),
            x.len()
        )))
    } else if nthreads == 0 {
        Err(ProjectError::InvalidArgs(
            "distributed pcg_solve needs at least one thread".into(),
        ))
    } else {
        Ok(())
    };
    agree_result(ctx, ready)?;

    // Пользовательские операции могут вернуть ошибку только на части рангов.
    // Согласуем её до следующего глобального скалярного произведения.
    let operator = |u: &[f64], v: &mut [f64]| agree_result(ctx, operator(u, v));
    let prec = |r: &[f64], z: &mut [f64]| agree_result(ctx, prec(r, z));

    let mut iter_num = 0usize;
    let PcgWorkspace { residual, z, p, ap } = workspace;

    compute_residual(&operator, x, b, residual)?;
    let b_norm = global_norm(ctx, b, nthreads)?;
    prec(residual, z)?;
    p.copy_from_slice(z);

    let mut r_norm;
    loop {
        if iter_num >= MAX_ITER {
            compute_residual(&operator, x, b, ap)?;
            r_norm = global_norm(ctx, ap, nthreads)?;
            if stop_check(r_norm, b_norm, iter_num)? == StopStatus::Success {
                break;
            }
        }
        r_norm = global_norm(ctx, residual, nthreads)?;
        if r_norm <= ABS_TOL + REL_TOL * b_norm {
            compute_residual(&operator, x, b, ap)?;
            r_norm = global_norm(ctx, ap, nthreads)?;
            match stop_check(r_norm, b_norm, iter_num)? {
                StopStatus::Success => break,
                StopStatus::Continue => {
                    residual.copy_from_slice(ap);
                    prec(residual, z)?;
                    p.copy_from_slice(z);
                    continue;
                }
            }
        } else if !r_norm.is_finite() {
            return Err(ProjectError::Numerical(
                "Infinite residual norm in PCG".into(),
            ));
        }

        operator(p, ap)?;
        let delta = global_dot(ctx, p, ap, nthreads)?;
        let p_norm = global_norm(ctx, p, nthreads)?;
        let ap_norm = global_norm(ctx, ap, nthreads)?;
        if !delta.is_finite() || delta <= CURVATURE_FACTOR * f64::EPSILON * p_norm * ap_norm {
            compute_residual(&operator, x, b, residual)?;
            r_norm = global_norm(ctx, residual, nthreads)?;
            if stop_check(r_norm, b_norm, iter_num)? != StopStatus::Success {
                return Err(ProjectError::Numerical(
                    "nonpositive curvature p'Ap in conjugate gradients".into(),
                ));
            }
            break;
        }

        iter_num += 1;

        let denom_for_beta = global_dot(ctx, residual, z, nthreads)?;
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

        // локально: x ← x + α p, r ← r − α Ap
        local_axpy(p, x, alpha, nthreads)?;
        local_axpy(ap, residual, -alpha, nthreads)?;
        prec(residual, z)?;

        let beta = global_dot(ctx, residual, z, nthreads)? / denom_for_beta;
        if !beta.is_finite() {
            return Err(ProjectError::Numerical(
                "non-finite direction coefficient in conjugate gradients".into(),
            ));
        }
        // локально: p ← z + β p
        combine_direction(z, p, beta);
    }

    Ok(PcgInfo {
        iterations: iter_num,
        residual: r_norm,
    })
}

#[cfg(test)]
mod tests {
    use super::local_axpy;

    #[test]
    fn rank_without_unknowns_skips_the_update() {
        local_axpy(&[], &mut [], 2.0, 3).unwrap();

        let mut y = [1.0, 2.0, 3.0];
        local_axpy(&[1.0, 1.0, 1.0], &mut y, 2.0, 2).unwrap();
        assert_eq!(y, [3.0, 4.0, 5.0]);
        assert!(local_axpy(&[1.0], &mut y, 2.0, 1).is_err());
    }
}
