//! Распределённый предобусловленный метод сопряжённых градиентов.
//!
//! Каждый ранг хранит только свой кусок неизвестных и обновляет его
//! локально. Скалярные произведения и нормы суммируются по процессам:
//! у всех рангов одни и те же \(\alpha\), \(\beta\) и решение об останове.

use crate::ReductionAndSolution::reduction::dot;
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

    fn len(&self) -> usize {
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

/// `p ← z + β p` на куске ранга.
fn combine_direction(z: &[f64], p: &mut [f64], beta: f64) {
    for (pi, &zi) in p.iter_mut().zip(z.iter()) {
        *pi = zi + beta * *pi;
    }
}
