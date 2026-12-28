//! Распределённый предобусловленный метод сопряжённых градиентов.
//!
//! Каждый ранг хранит только свой кусок неизвестных и обновляет его
//! локально. Скалярные произведения и нормы суммируются по процессам:
//! у всех рангов одни и те же \(\alpha\), \(\beta\) и решение об останове.

use std::sync::Mutex;

use super::agree_result;
use crate::ReductionAndSolution::pcg::VectorOperator;
use crate::ReductionAndSolution::pcg::{PcgInfo, StopStatus, compute_residual, stop_check};
use crate::errors::{ProjectError, ProjectResult};
use crate::mpi::Context;
use crate::parallel::ParallelContext;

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
    /// Первое касание: поток i обнуляет один и тот же диапазон во всех четырёх векторах.
    pub fn new(n: usize, pool: &ParallelContext) -> Self {
        // До запуска рабочих потоков только резервируем память.
        let mut fields = std::array::from_fn(|_| Box::<[f64]>::new_uninit_slice(n));
        if n > 0 {
            let block = n.div_ceil(pool.nthreads());
            let chunks = fields
                .each_mut()
                .map(|field| field.chunks_mut(block).map(Mutex::new).collect::<Vec<_>>());
            pool.install(|| {
                rayon::broadcast(|worker| {
                    for field in &chunks {
                        if let Some(chunk) = field.get(worker.index()) {
                            let mut values =
                                chunk.lock().expect("участок принадлежит одному потоку");
                            for value in values.iter_mut() {
                                value.write(0.0);
                            }
                        }
                    }
                });
            });
        }
        // SAFETY: кусков не больше, чем потоков. broadcast завершил запись
        // во все куски каждого массива. При n == 0 массивы пусты.
        let [residual, z, p, ap] = fields.map(|field| unsafe { field.assume_init() }.into_vec());
        Self { residual, z, p, ap }
    }

    pub fn is_empty(&self) -> bool {
        self.residual.is_empty()
    }

    pub fn len(&self) -> usize {
        self.residual.len()
    }
}

/// Скалярное произведение по всем рангам: сумма локальных вкладов.
fn global_dot(ctx: &Context, a: &[f64], b: &[f64], pool: &ParallelContext) -> ProjectResult<f64> {
    let local = pool.dot(a, b)?;
    Ok(ctx.allreduce_sum(local))
}

/// Норма \(\ell_2\) по всем рангам.
fn global_norm(ctx: &Context, a: &[f64], pool: &ParallelContext) -> ProjectResult<f64> {
    Ok(global_dot(ctx, a, a, pool)?.sqrt())
}

/// pcg_solve(ctx, prec, operator, x, b, workspace, pool) -> Result<PcgInfo, ProjectError>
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
/// - `pool`: пул Rayon для локальных векторных операций.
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
    prec: &VectorOperator<'_>,
    operator: &VectorOperator<'_>,
    x: &mut [f64],
    b: &[f64],
    workspace: &mut PcgWorkspace,
    pool: &ParallelContext,
) -> ProjectResult<PcgInfo> {
    // Публичный оператор может вернуть ошибку только на одном ранге.
    let operator = |u: &[f64], v: &mut [f64]| agree_result(ctx, operator(u, v));
    pcg_solve_collective(ctx, prec, &operator, x, b, workspace, pool)
}

/// Оператор уже согласует ошибки на всех рангах до возврата из вызова.
pub(crate) fn pcg_solve_collective(
    ctx: &Context,
    prec: &VectorOperator<'_>,
    operator: &VectorOperator<'_>,
    x: &mut [f64],
    b: &[f64],
    workspace: &mut PcgWorkspace,
    pool: &ParallelContext,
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
    } else {
        Ok(())
    };
    agree_result(ctx, ready)?;
    let PcgWorkspace { residual, z, p, ap } = workspace;

    // Предобусловливатель в обоих случаях может вернуть локальную ошибку.
    let prec = |r: &[f64], z: &mut [f64]| agree_result(ctx, prec(r, z));

    let mut iter_num = 0usize;

    compute_residual(operator, x, b, residual)?;
    let b_norm = global_norm(ctx, b, pool)?;
    prec(residual, z)?;
    p.copy_from_slice(z);

    let mut r_norm;
    loop {
        if iter_num >= MAX_ITER {
            compute_residual(operator, x, b, ap)?;
            r_norm = global_norm(ctx, ap, pool)?;
            if stop_check(r_norm, b_norm, iter_num)? == StopStatus::Success {
                break;
            }
        }
        r_norm = global_norm(ctx, residual, pool)?;
        if r_norm <= ABS_TOL + REL_TOL * b_norm {
            compute_residual(operator, x, b, ap)?;
            r_norm = global_norm(ctx, ap, pool)?;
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
        let delta = global_dot(ctx, p, ap, pool)?;
        let p_norm = global_norm(ctx, p, pool)?;
        let ap_norm = global_norm(ctx, ap, pool)?;
        if !delta.is_finite() || delta <= CURVATURE_FACTOR * f64::EPSILON * p_norm * ap_norm {
            compute_residual(operator, x, b, residual)?;
            r_norm = global_norm(ctx, residual, pool)?;
            if stop_check(r_norm, b_norm, iter_num)? != StopStatus::Success {
                return Err(ProjectError::Numerical(
                    "nonpositive curvature p'Ap in conjugate gradients".into(),
                ));
            }
            break;
        }

        iter_num += 1;

        let denom_for_beta = global_dot(ctx, residual, z, pool)?;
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
        pool.axpy(p, x, alpha)?;
        pool.axpy(ap, residual, -alpha)?;
        prec(residual, z)?;

        let beta = global_dot(ctx, residual, z, pool)? / denom_for_beta;
        if !beta.is_finite() {
            return Err(ProjectError::Numerical(
                "non-finite direction coefficient in conjugate gradients".into(),
            ));
        }
        // локально: p ← z + β p
        pool.combine_direction(z, p, beta);
    }

    Ok(PcgInfo {
        iterations: iter_num,
        residual: r_norm,
    })
}

#[cfg(test)]
mod tests {
    use super::{ParallelContext, PcgWorkspace};

    #[test]
    fn workspace_initializes_all_four_vectors() {
        for threads in [1, 3, 8] {
            let pool = ParallelContext::new(threads).unwrap();
            for n in [0, 1, 5, 24, 65537] {
                let ws = PcgWorkspace::new(n, &pool);
                for field in [&ws.residual, &ws.z, &ws.p, &ws.ap] {
                    assert_eq!(field.len(), n);
                    assert!(field.iter().all(|&x| x == 0.0));
                }
            }
        }
    }

    #[test]
    fn rank_without_unknowns_skips_the_update() {
        let pool = ParallelContext::new(3).unwrap();
        pool.axpy(&[], &mut [], 2.0).unwrap();

        let mut y = [1.0, 2.0, 3.0];
        pool.axpy(&[1.0, 1.0, 1.0], &mut y, 2.0).unwrap();
        assert_eq!(y, [3.0, 4.0, 5.0]);
        assert!(pool.axpy(&[1.0], &mut y, 2.0).is_err());
    }
}
