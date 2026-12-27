//! Энергия и вязкость, пока ветки участников не слиты.
//!
//! Цикл по времени и отчёт лежат в [`crate::solver`]. После чтения
//! контрольной точки работа и потери нового отрезка снова нули — это делает цикл.

use crate::DistributedOperatorsAndCheckpoint::StripExchange;
use crate::data::Data;
use crate::errors::{ProjectError, ProjectResult};
use crate::grid::Grid;
use crate::mpi::Context;
use crate::parallel::ParallelContext;
use crate::tmp::newmark::{self, SystemFactors};

pub(crate) fn with_viscosity(data: &Data) -> ProjectResult<Data> {
    let grid = data.grid().clone();
    let lx = grid.lx();
    Data::new(
        grid,
        data.flexural(),
        data.nu(),
        data.density(),
        [
            data.pillow().x0(),
            data.pillow().x1(),
            data.pillow().y0(),
            data.pillow().y1(),
        ],
        data.ks(),
        [
            data.load().x0(),
            data.load().x1(),
            data.load().y0(),
            data.load().y1(),
        ],
        data.q(),
        move |x, _| 0.02 * (1.0 + x / lx),
    )
}

pub(crate) fn mechanical_energy(
    ctx: &Context,
    pool: &ParallelContext,
    grid: &Grid,
    exchange: &mut StripExchange<'_>,
    data: &Data,
    velocity: &[f64],
    deflection: &[f64],
    scratch: &mut [f64],
) -> ProjectResult<f64> {
    newmark::apply_coeff(
        ctx,
        grid,
        exchange,
        data,
        SystemFactors {
            mass: 1.0,
            damping: 0.0,
            stiffness: 0.0,
        },
        velocity,
        scratch,
    )?;
    let kinetic = newmark::global_dot(ctx, pool, velocity, scratch)?;
    newmark::apply_coeff(
        ctx,
        grid,
        exchange,
        data,
        newmark::stiffness(),
        deflection,
        scratch,
    )?;
    let potential = newmark::global_dot(ctx, pool, deflection, scratch)?;
    let value = newmark::energy(kinetic, potential);
    if value.is_finite() {
        Ok(value)
    } else {
        Err(ProjectError::Numerical("энергия шага не конечна".into()))
    }
}
