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

use crate::BfsAndGeometry::bending::{bending_element, bending_element_diagonal};
use crate::BfsAndGeometry::viscous::{viscous_element, viscous_element_diagonal};
use crate::DistributedOperatorsAndCheckpoint::PcgWorkspace;
use crate::ReductionAndSolution::pcg::PcgInfo;
use crate::data::Data;
use crate::errors::{ProjectError, ProjectResult};
use crate::grid::Grid;
use crate::mpi::InverseDiagonal;
use crate::solver::{OwnedSystem, solve_owned};
use crate::tmp::forms::{
    element_load, element_mass_action, element_mass_diagonal, element_support_action,
    element_support_diagonal,
};

const OMEGA: f64 = 5.0;

/// Множители матриц `M`, `C` и `K` в системе шага.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SystemFactors {
    pub mass: f64,
    pub damping: f64,
    pub stiffness: f64,
}

/// Полоса ранга: своя система, постановка и число потоков.
// Структура заводилась, чтобы удобнее передавать аргументы в функции.
pub struct PlateStrip<'a, 'e> {
    pub system: OwnedSystem<'a, 'e>,
    pub data: &'a Data,
    pub nthreads: usize,
}

impl PlateStrip<'_, '_> {
    /// Вектор нагрузки `amplitude · ∫ N_r dΩ` по площадке нагрузки на куске ранга.
    pub(crate) fn load_into(
        &mut self,
        amplitude: f64,
        zeros: &mut [f64],
        out: &mut [f64],
    ) -> ProjectResult<()> {
        let data = self.data;
        zeros.fill(0.0);
        self.system.exchange.apply(
            &|grid, i, j, _| {
                if data.on_load(i, j)? {
                    element_load(grid.h_xi(i)?, grid.h_yi(j)?, amplitude)
                } else {
                    Ok([0.0; 16])
                }
            },
            self.system.grid,
            self.system.ctx,
            zeros,
            out,
        )
    }

    /// `out = (m M + c C + k K) u` на куске ранга, множители берутся из `factors`.
    pub(crate) fn apply(
        &mut self,
        factors: SystemFactors,
        u: &[f64],
        out: &mut [f64],
    ) -> ProjectResult<()> {
        let data = self.data;
        self.system.exchange.apply(
            &|grid, i, j, values| action_of(data, factors, grid, i, j, values),
            self.system.grid,
            self.system.ctx,
            u,
            out,
        )
    }

    /// Скалярное произведение кусков, сложенное по всем рангам.
    pub(crate) fn dot(&self, left: &[f64], right: &[f64]) -> f64 {
        let local = left.iter().zip(right).map(|(a, b)| a * b).sum();
        self.system.ctx.allreduce_sum(local)
    }
}

/// Система шага: шаг по времени, множители и диагональ.
// Структура заводилась, чтобы удобнее передавать аргументы в функции.
#[derive(Clone, Copy)]
pub struct StepSystem<'a> {
    pub tau: f64,
    pub factors: SystemFactors,
    pub diag: &'a [f64],
}

impl<'a> StepSystem<'a> {
    /// Множители `M + τ/2 C + τ²/4 K` берутся из `tau`, поэтому не расходятся с ним.
    pub fn new(tau: f64, diag: &'a [f64]) -> ProjectResult<Self> {
        Ok(Self {
            tau,
            factors: system_factors(tau)?,
            diag,
        })
    }
}

/// Прогиб, скорость и ускорение одного шага.
// Структура заводилась, чтобы удобнее передавать аргументы в функции.
pub struct MotionView<'a> {
    pub d: &'a mut [f64],
    pub v: &'a mut [f64],
    pub a: &'a mut [f64],
}

/// Короткие векторы PCG и полные буферы нагрузки, жёсткости и вязкости.
// Структура заводилась, чтобы удобнее передавать аргументы в функции.
pub struct StepWorkspace {
    pub pcg: PcgWorkspace,
    pub short_x: Vec<f64>,
    pub short_b: Vec<f64>,
    pub zeros: Vec<f64>,
    pub load_now: Vec<f64>,
    pub load_next: Vec<f64>,
    pub stiff: Vec<f64>,
    pub damp: Vec<f64>,
    pub previous_v: Vec<f64>,
}

impl StepWorkspace {
    /// `free_len` — длина свободных степеней свободы, `n` — длина полного вектора ранга.
    pub fn new(free_len: usize, n: usize) -> Self {
        Self {
            pcg: PcgWorkspace::new(free_len),
            short_x: vec![0.0; free_len],
            short_b: vec![0.0; free_len],
            zeros: vec![0.0; n],
            load_now: vec![0.0; n],
            load_next: vec![0.0; n],
            stiff: vec![0.0; n],
            damp: vec![0.0; n],
            previous_v: vec![0.0; n],
        }
    }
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
pub fn step(
    plate: &mut PlateStrip<'_, '_>,
    time: f64,
    step_system: StepSystem<'_>,
    motion: &mut MotionView<'_>,
    workspace: &mut StepWorkspace,
    work: &mut f64,
    loss: &mut f64,
) -> ProjectResult<PcgInfo> {
    let tau = step_system.tau;
    workspace.previous_v.copy_from_slice(motion.v);
    let amplitude = plate.data.q() * (OMEGA * time).cos();
    plate.load_into(amplitude, &mut workspace.zeros, &mut workspace.load_now)?;
    predict(tau, motion.d, motion.v, motion.a)?;
    let amplitude = plate.data.q() * (OMEGA * (time + tau)).cos();
    plate.load_into(amplitude, &mut workspace.zeros, &mut workspace.load_next)?;
    plate.apply(stiffness(), motion.d, &mut workspace.stiff)?;
    plate.apply(damping(), motion.v, &mut workspace.damp)?;
    for ((kd, &cv), &force) in workspace
        .stiff
        .iter_mut()
        .zip(workspace.damp.iter())
        .zip(workspace.load_next.iter())
    {
        *kd = force - cv - *kd;
    }
    let free = plate.system.free;
    free.restrict_into(&workspace.stiff, &mut workspace.short_b)?;
    free.restrict_into(motion.a, &mut workspace.short_x)?;
    let info = solve_linear(plate, step_system.factors, step_system.diag, workspace)?;
    free.expand_into(&workspace.short_x, motion.a)?;
    correct(tau, motion.d, motion.v, motion.a)?;
    mean_velocity(&mut workspace.previous_v, motion.v)?;
    for (slot, &next) in workspace
        .load_now
        .iter_mut()
        .zip(workspace.load_next.iter())
    {
        *slot = 0.5 * (*slot + next);
    }
    *work += tau * plate.dot(&workspace.previous_v, &workspace.load_now);
    plate.apply(damping(), &workspace.previous_v, &mut workspace.damp)?;
    *loss += tau * plate.dot(&workspace.previous_v, &workspace.damp);
    Ok(info)
}

pub(crate) fn mass() -> SystemFactors {
    SystemFactors {
        mass: 1.0,
        damping: 0.0,
        stiffness: 0.0,
    }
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

pub(crate) fn solve_linear(
    plate: &mut PlateStrip<'_, '_>,
    factors: SystemFactors,
    diag: &[f64],
    workspace: &mut StepWorkspace,
) -> ProjectResult<PcgInfo> {
    let inverse = InverseDiagonal::new(diag)?;
    let data = plate.data;
    let nthreads = plate.nthreads;
    let StepWorkspace {
        pcg,
        short_x,
        short_b,
        ..
    } = workspace;
    solve_owned(
        &mut plate.system,
        &|grid, i, j, u| action_of(data, factors, grid, i, j, u),
        &|residual, z| inverse.apply(residual, z),
        short_x,
        short_b,
        pcg,
        nthreads,
    )
}

pub(crate) fn diagonal_of(
    data: &Data,
    factors: SystemFactors,
    grid: &Grid,
    i: usize,
    j: usize,
    values: &[f64; 16],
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
        let eta = |x, y| data.eta(x, y);
        let viscous = viscous_element_diagonal(&eta, data.flexural(), data.nu());
        add(&mut diag, viscous(grid, i, j, values)?, factors.damping);
    }
    if factors.stiffness != 0.0 {
        let mut elastic = bending_element_diagonal(data.flexural(), data.nu())(grid, i, j, values)?;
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
        let eta = |x, y| data.eta(x, y);
        let viscous = viscous_element(&eta, data.flexural(), data.nu());
        add(&mut force, viscous(grid, i, j, u)?, factors.damping);
    }
    if factors.stiffness != 0.0 {
        let mut elastic = bending_element(data.flexural(), data.nu())(grid, i, j, u)?;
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
