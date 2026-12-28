//! Заглушка: схема Ньюмарка `β = 1/4`, `γ = 1/2` на куске вектора ранга.
//!
//! Схема из 1.2.12 описания алгоритма:
//!
//! ```text
//! d_p = d_n + τ v_n + τ²/4 a_n,      v_p = v_n + τ/2 a_n,
//! (M + τ/2 C + τ²/4 K) a_{n+1} = f(t_{n+1}) − C v_p − K d_p,
//! d_{n+1} = d_p + τ²/4 a_{n+1},      v_{n+1} = v_p + τ/2 a_{n+1}.
//! ```
//!
//! [`predict`] и [`correct`] меняют только свой кусок векторов.
//! [`step`] делает один полный шаг: нагрузка, прогноз, система
//! `M + τ/2 C + τ²/4 K` через распределённый PCG, коррекция, работа и потери.

use crate::BfsAndGeometry::bending::{bending_matrix, element_bending_action};
use crate::DistributedOperatorsAndCheckpoint::{
    OwnedFree, PcgWorkspace, StripExchange, agree_result,
};
use crate::ReductionAndSolution::pcg::PcgInfo;
use crate::ViscousFormAndNuma::viscous::{Rectangle, element_viscous_action, viscous_matrix};
use crate::data::Data;
use crate::errors::{ProjectError, ProjectResult};
use crate::grid::Grid;
use crate::mpi::Context;
use crate::parallel::ParallelContext;
use crate::solver::solve_owned;
use crate::tmp::forms::{
    element_load, element_mass_action, element_mass_diagonal, element_support_action,
    element_support_diagonal,
};
use rayon::prelude::*;

const OMEGA: f64 = 5.0;

/// Множители матриц `M`, `C` и `K` в системе шага.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SystemFactors {
    pub mass: f64,
    pub damping: f64,
    pub stiffness: f64,
}

/// Множители системы шага: `M + τ/2 C + τ²/4 K`.
pub fn system_factors(tau: f64) -> ProjectResult<SystemFactors> {
    if !tau.is_finite() || tau <= 0.0 {
        return Err(ProjectError::InvalidArgs(
            "шаг по времени должен быть конечным и положительным".into(),
        ));
    }
    Ok(SystemFactors {
        mass: 1.0,
        damping: tau / 2.0,
        stiffness: tau * tau / 4.0,
    })
}

fn same_lengths(d: &[f64], v: &[f64], a: &[f64]) -> ProjectResult<()> {
    if d.len() != v.len() || d.len() != a.len() {
        return Err(ProjectError::DimensionMismatch(
            "прогиб, скорость и ускорение шага Ньюмарка разной длины".into(),
        ));
    }
    Ok(())
}

/// Предиктор на месте: `d ← d + τ v + τ²/4 a`, затем `v ← v + τ/2 a`.
pub fn predict(tau: f64, d: &mut [f64], v: &mut [f64], a: &[f64]) -> ProjectResult<()> {
    same_lengths(d, v, a)?;
    let quarter = tau * tau / 4.0;
    for ((d, v), &a) in d.iter_mut().zip(v.iter_mut()).zip(a) {
        *d += tau * *v + quarter * a;
        *v += tau / 2.0 * a;
    }
    Ok(())
}

/// Корректор на месте: `d ← d_p + τ²/4 a_{n+1}`, `v ← v_p + τ/2 a_{n+1}`.
pub fn correct(tau: f64, d: &mut [f64], v: &mut [f64], a_new: &[f64]) -> ProjectResult<()> {
    same_lengths(d, v, a_new)?;
    let quarter = tau * tau / 4.0;
    for ((d, v), &a) in d.iter_mut().zip(v.iter_mut()).zip(a_new) {
        *d += quarter * a;
        *v += tau / 2.0 * a;
    }
    Ok(())
}

/// Средняя скорость шага на месте: `mean ← (mean + v_new) / 2`, где в `mean` лежит `v_n`.
pub fn mean_velocity(mean: &mut [f64], v_new: &[f64]) -> ProjectResult<()> {
    if mean.len() != v_new.len() {
        return Err(ProjectError::DimensionMismatch(
            "скорости начала и конца шага разной длины".into(),
        ));
    }
    for (mean, &v) in mean.iter_mut().zip(v_new) {
        *mean = 0.5 * (*mean + v);
    }
    Ok(())
}

/// Энергия `E = (v'Mv + d'Kd) / 2` по двум уже просуммированным формам.
pub fn energy(v_mass_v: f64, d_stiffness_d: f64) -> f64 {
    0.5 * (v_mass_v + d_stiffness_d)
}

/// Один шаг Ньюмарка на полосе: прогноз, PCG для ускорения, коррекция, работа и потери.
#[allow(clippy::too_many_arguments)]
pub fn step(
    ctx: &Context,
    grid: &Grid,
    exchange: &mut StripExchange<'_>,
    free: &OwnedFree,
    data: &Data,
    tau: f64,
    time: f64,
    factors: SystemFactors,
    step_diag: &[f64],
    d: &mut [f64],
    v: &mut [f64],
    a: &mut [f64],
    workspace: &mut PcgWorkspace,
    short_x: &mut [f64],
    short_b: &mut [f64],
    zeros: &mut [f64],
    load_now: &mut [f64],
    load_next: &mut [f64],
    stiff: &mut [f64],
    damp: &mut [f64],
    previous_v: &mut [f64],
    work: &mut f64,
    loss: &mut f64,
    pool: &ParallelContext,
) -> ProjectResult<PcgInfo> {
    // До изменения состояния все ранги должны подтвердить размеры своих буферов.
    let full = [
        d.len(),
        v.len(),
        a.len(),
        zeros.len(),
        load_now.len(),
        load_next.len(),
        stiff.len(),
        damp.len(),
        previous_v.len(),
    ];
    let short = [
        short_x.len(),
        short_b.len(),
        step_diag.len(),
        workspace.len(),
    ];
    let ready =
        if full.iter().any(|&n| n != free.owned_len()) || short.iter().any(|&n| n != free.len()) {
            Err(ProjectError::DimensionMismatch(
                "размеры буферов шага Ньюмарка не совпадают с полосой ранга".into(),
            ))
        } else {
            Ok(())
        };
    agree_result(ctx, ready)?;
    previous_v.copy_from_slice(v);
    let amplitude = data.q() * (OMEGA * time).cos();
    load_into(ctx, grid, exchange, data, amplitude, zeros, load_now)?;
    predict(tau, d, v, a)?;
    let amplitude = data.q() * (OMEGA * (time + tau)).cos();
    load_into(ctx, grid, exchange, data, amplitude, zeros, load_next)?;
    apply_coeff(ctx, grid, exchange, data, stiffness(), d, stiff)?;
    apply_coeff(ctx, grid, exchange, data, damping(), v, damp)?;
    for ((kd, &cv), &force) in stiff.iter_mut().zip(damp.iter()).zip(load_next.iter()) {
        *kd = force - cv - *kd;
    }
    free.restrict_into(stiff, short_b)?;
    free.restrict_into(a, short_x)?;
    let info = solve_linear(
        ctx, grid, free, exchange, data, factors, step_diag, short_x, short_b, workspace, pool,
    )?;
    free.expand_into(short_x, a)?;
    correct(tau, d, v, a)?;
    mean_velocity(previous_v, v)?;
    for (slot, &next) in load_now.iter_mut().zip(load_next.iter()) {
        *slot = 0.5 * (*slot + next);
    }
    *work += tau * global_dot(ctx, pool, previous_v, load_now)?;
    apply_coeff(ctx, grid, exchange, data, damping(), previous_v, damp)?;
    *loss += tau * global_dot(ctx, pool, previous_v, damp)?;
    Ok(info)
}

pub(crate) fn stiffness() -> SystemFactors {
    SystemFactors {
        mass: 0.0,
        damping: 0.0,
        stiffness: 1.0,
    }
}

pub(crate) fn damping() -> SystemFactors {
    SystemFactors {
        mass: 0.0,
        damping: 1.0,
        stiffness: 0.0,
    }
}

/// Применить предобусловливатель Якоби к невязке на своём ранге.
fn apply_jacobi(
    residual: &[f64],
    diag: &[f64],
    z: &mut [f64],
    pool: &ParallelContext,
) -> ProjectResult<()> {
    if residual.len() != diag.len() || residual.len() != z.len() {
        return Err(ProjectError::DimensionMismatch(
            "Длины невязки, диагонали Якоби и результата должны совпадать".into(),
        ));
    }
    pool.install(|| {
        z.par_iter_mut()
            .zip(residual)
            .zip(diag)
            .for_each(|((z_i, &r_i), &a_ii)| *z_i = r_i / a_ii);
    });
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn solve_linear(
    ctx: &Context,
    grid: &Grid,
    free: &OwnedFree,
    exchange: &mut StripExchange<'_>,
    data: &Data,
    factors: SystemFactors,
    diag: &[f64],
    x: &mut [f64],
    b: &[f64],
    workspace: &mut PcgWorkspace,
    pool: &ParallelContext,
) -> ProjectResult<PcgInfo> {
    let prec = |residual: &[f64], z: &mut [f64]| apply_jacobi(residual, diag, z, pool);
    solve_owned(
        ctx,
        grid,
        free,
        exchange,
        &|grid, i, j, u| action_of(data, factors, grid, i, j, u),
        &prec,
        x,
        b,
        workspace,
        pool,
    )
}

pub(crate) fn load_into(
    ctx: &Context,
    grid: &Grid,
    exchange: &mut StripExchange<'_>,
    data: &Data,
    amplitude: f64,
    zeros: &mut [f64],
    out: &mut [f64],
) -> ProjectResult<()> {
    zeros.fill(0.0);
    exchange.apply(
        &|grid, i, j, _| {
            if data.on_load(i, j)? {
                element_load(grid.h_xi(i)?, grid.h_yi(j)?, amplitude)
            } else {
                Ok([0.0; 16])
            }
        },
        grid,
        ctx,
        zeros,
        out,
    )
}

pub(crate) fn apply_coeff(
    ctx: &Context,
    grid: &Grid,
    exchange: &mut StripExchange<'_>,
    data: &Data,
    factors: SystemFactors,
    u: &[f64],
    out: &mut [f64],
) -> ProjectResult<()> {
    exchange.apply(
        &|grid, i, j, values| action_of(data, factors, grid, i, j, values),
        grid,
        ctx,
        u,
        out,
    )
}

pub(crate) fn diagonal_of(
    data: &Data,
    factors: SystemFactors,
    grid: &Grid,
    i: usize,
    j: usize,
) -> ProjectResult<[f64; 16]> {
    let (hx, hy) = (grid.h_xi(i)?, grid.h_yi(j)?);
    let mut diag = [0.0; 16];
    if factors.mass != 0.0 {
        add(
            &mut diag,
            element_mass_diagonal(hx, hy, data.density())?,
            factors.mass,
        );
    }
    if factors.damping != 0.0 {
        let rectangle = Rectangle::from_grid(grid, i, j)?;
        let viscous = viscous_matrix(
            rectangle,
            &|x, y| data.eta(x, y),
            data.flexural(),
            data.nu(),
        )?
        .1;
        add(&mut diag, viscous, factors.damping);
    }
    if factors.stiffness != 0.0 {
        let mut elastic = bending_matrix(hx, hy, data.flexural(), data.nu())?.1;
        if data.on_pillow(i, j)? {
            add(
                &mut elastic,
                element_support_diagonal(hx, hy, data.ks())?,
                1.0,
            );
        }
        add(&mut diag, elastic, factors.stiffness);
    }
    Ok(diag)
}

/// Согласуем ошибки локальной редукции до суммирования по рангам.
pub(crate) fn global_dot(
    ctx: &Context,
    pool: &ParallelContext,
    a: &[f64],
    b: &[f64],
) -> ProjectResult<f64> {
    let local = agree_result(ctx, pool.dot(a, b))?;
    Ok(ctx.allreduce_sum(local))
}

fn action_of(
    data: &Data,
    factors: SystemFactors,
    grid: &Grid,
    i: usize,
    j: usize,
    u: &[f64; 16],
) -> ProjectResult<[f64; 16]> {
    let (hx, hy) = (grid.h_xi(i)?, grid.h_yi(j)?);
    let mut force = [0.0; 16];
    if factors.mass != 0.0 {
        add(
            &mut force,
            element_mass_action(hx, hy, data.density(), u)?,
            factors.mass,
        );
    }
    if factors.damping != 0.0 {
        let rectangle = Rectangle::from_grid(grid, i, j)?;
        let viscous = element_viscous_action(
            rectangle,
            &|x, y| data.eta(x, y),
            data.flexural(),
            data.nu(),
            u,
        )?;
        add(&mut force, viscous, factors.damping);
    }
    if factors.stiffness != 0.0 {
        let mut elastic = element_bending_action(hx, hy, data.flexural(), data.nu(), u)?;
        if data.on_pillow(i, j)? {
            add(
                &mut elastic,
                element_support_action(hx, hy, data.ks(), u)?,
                1.0,
            );
        }
        add(&mut force, elastic, factors.stiffness);
    }
    Ok(force)
}

fn add(dst: &mut [f64; 16], src: [f64; 16], scale: f64) {
    for (slot, value) in dst.iter_mut().zip(src) {
        *slot += scale * value;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn jacobi_matches_serial_for_empty_and_uneven_vectors() {
        for threads in [1, 3, 8] {
            let pool = ParallelContext::new(threads).unwrap();
            for n in [0, 1, 5, 4097] {
                let r: Vec<_> = (0..n).map(|i| i as f64 - 2.5).collect();
                let diag: Vec<_> = (0..n).map(|i| (i % 7 + 1) as f64).collect();
                let mut z = vec![f64::NAN; n];
                apply_jacobi(&r, &diag, &mut z, &pool).unwrap();
                for i in 0..n {
                    assert_eq!(z[i], r[i] / diag[i]);
                }
            }
        }
    }

    #[test]
    fn jacobi_rejects_mismatched_lengths_before_writing() {
        let pool = ParallelContext::new(2).unwrap();
        let mut z = [7.0, 8.0];
        assert!(apply_jacobi(&[1.0, 2.0], &[3.0], &mut z, &pool).is_err());
        assert!(apply_jacobi(&[1.0], &[3.0], &mut z, &pool).is_err());
        assert_eq!(z, [7.0, 8.0]);
    }

    /// Один осциллятор `m a + c v + k d = f`: шаг сохраняет баланс энергии.
    #[test]
    fn scalar_oscillator_keeps_the_energy_balance() {
        let (m, c, k, tau, omega) = (2.0, 0.3, 5.0, 0.01, 5.0);
        let factors = system_factors(tau).unwrap();
        let lhs = factors.mass * m + factors.damping * c + factors.stiffness * k;
        let force = |t: f64| (omega * t).cos();
        let (mut d, mut v) = ([0.0], [0.0]);
        let mut a = [force(0.0) / m];
        let (mut work, mut loss) = (0.0, 0.0);
        for step in 0..200 {
            let (t0, t1) = (step as f64 * tau, (step + 1) as f64 * tau);
            let mut mean = v;
            predict(tau, &mut d, &mut v, &a).unwrap();
            a = [(force(t1) - c * v[0] - k * d[0]) / lhs];
            correct(tau, &mut d, &mut v, &a).unwrap();
            mean_velocity(&mut mean, &v).unwrap();
            work += tau * mean[0] * 0.5 * (force(t0) + force(t1));
            loss += tau * c * mean[0] * mean[0];
        }
        let total = energy(m * v[0] * v[0], k * d[0] * d[0]);
        assert!(total > 0.0 && loss > 0.0);
        assert!(
            (total - (work - loss)).abs() < 1e-12,
            "{total} {work} {loss}"
        );
    }

    #[test]
    fn bad_step_and_lengths_are_rejected() {
        assert!(system_factors(0.0).is_err());
        assert!(system_factors(f64::NAN).is_err());
        assert!(predict(0.1, &mut [0.0], &mut [0.0, 0.0], &[0.0]).is_err());
        assert!(correct(0.1, &mut [0.0], &mut [0.0], &[]).is_err());
        assert!(mean_velocity(&mut [0.0], &[]).is_err());
    }
}
