//! Умножение локального вектора на `K` и на `C_b`.

use super::super::Context;
use super::distribution::Distribution;
use super::exchange::local_slots;
use super::workspace::{ElementColumns, LocalWorkspace, element_forces};
use crate::BfsAndGeometry::bending::bending_element;
use crate::BfsAndGeometry::viscous::viscous_element;
use crate::errors::{ProjectError, ProjectResult};
use crate::grid::Grid;
use mpi::collective::SystemOperation;
use mpi::environment::time;
use mpi::traits::*;

/// Изгибная жёсткость `D` и коэффициент Пуассона. 
// Структура заводилась, чтобы удобнее передавать аргументы в функции.
#[derive(Clone, Copy, Debug)]
pub struct Bending {
    pub flexural: f64,
    pub nu: f64,
}

/// Среда, сетка, таблица локальных номеров, векторы `u` и `v`,
/// буферы из `prepare` и число кусков. Умножение прибавляет силу к `v`.
// Структура заводилась, чтобы удобнее передавать аргументы в функции.
pub struct LocalMultiply<'a> {
    pub ctx: &'a Context,
    pub grid: &'a Grid,
    pub local_of_global: &'a [Option<usize>],
    pub u: &'a mut [f64],
    pub v: &'a mut [f64],
    pub workspace: &'a mut LocalWorkspace,
    pub nthreads: usize,
}

/// Накопленные умножения одного ранга. Времена — секунды по `MPI_Wtime`.
///
/// `calls` — сколько умножений вошло в суммы.
/// `compute` — силы своих прямоугольников и их сложение в `v`.
/// `exchange` — передача значений фиктивных узлов и возврат их сил, включая ожидание соседа.
/// `sync` — согласование успешности проверок и элементного счёта между рангами;
/// здесь быстрые ранги ждут самого медленного.
/// `total` — весь вызов; остаток `total - compute - exchange - sync` уходит
/// на местные проверки аргументов.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ActionTiming {
    pub calls: u64,
    pub compute: f64,
    pub exchange: f64,
    pub sync: f64,
    pub total: f64,
}

impl ActionTiming {
    /// max_over_ranks(ctx) -> ActionTiming
    ///
    /// Покомпонентный максимум по всем рангам: виден самый медленный процесс
    /// на каждом участке. Коллективный вызов, его делают все ранги.
    pub fn max_over_ranks(&self, ctx: &Context) -> ActionTiming {
        ctx.assert_thread();
        let local = [
            self.calls as f64,
            self.compute,
            self.exchange,
            self.sync,
            self.total,
        ];
        let mut max = [0.0; 5];
        ctx.world
            .all_reduce_into(&local[..], &mut max[..], SystemOperation::max());
        ActionTiming {
            calls: max[0] as u64,
            compute: max[1],
            exchange: max[2],
            sync: max[3],
            total: max[4],
        }
    }
}

pub(super) fn check_bending_material(bending: Bending) -> ProjectResult<()> {
    if !bending.flexural.is_finite()
        || bending.flexural <= 0.0
        || !(-1.0 < bending.nu && bending.nu < 0.5)
    {
        return Err(ProjectError::InvalidArgs(
            "D должно быть конечным и положительным, а nu лежать в (-1, 0.5)".into(),
        ));
    }

    Ok(())
}

/// Все ранги принимают одно решение о продолжении обмена.
pub(super) fn agree_result<T>(ctx: &Context, local: ProjectResult<T>) -> ProjectResult<T> {
    let failed = if local.is_err() { 1.0 } else { 0.0 };
    if ctx.allreduce_sum(failed) == 0.0 {
        return local;
    }

    local.and_then(|_| {
        Err(ProjectError::InvalidArgs(
            "другой MPI-ранг сообщил об ошибке при сборке оператора".into(),
        ))
    })
}

fn validate_action(
    distribution: &Distribution,
    multiply: &LocalMultiply<'_>,
    parameters: ProjectResult<()>,
) -> ProjectResult<()> {
    parameters?;
    if multiply.nthreads == 0 {
        return Err(ProjectError::InvalidArgs(
            "число кусков должно быть положительным".into(),
        ));
    }

    let owned_len = distribution.owned.len();
    let local_len = owned_len + distribution.halo.len();
    if multiply.u.len() != local_len
        || multiply.v.len() != local_len
        || multiply.local_of_global.len() != multiply.grid.n_dofs()
    {
        return Err(ProjectError::DimensionMismatch(format!(
            "ожидались u и v длины {local_len} и таблица длины {}, \
             получены длины {}, {} и {}",
            multiply.grid.n_dofs(),
            multiply.u.len(),
            multiply.v.len(),
            multiply.local_of_global.len()
        )));
    }
    let chunk_count = multiply
        .nthreads
        .min(distribution.elements.len() * multiply.grid.n_y());
    let buffers_match = multiply.workspace.force.len() == local_len
        && multiply.workspace.partials.len() == chunk_count
        && multiply.workspace.threads() == chunk_count
        && multiply
            .workspace
            .partials
            .iter()
            .all(|partial| partial.len() == local_len);
    if !buffers_match {
        return Err(ProjectError::DimensionMismatch(format!(
            "рабочие буферы не совпадают с разрезом: ожидались {chunk_count} \
             кусков длины {local_len} и столько же потоков, получены {} кусков, \
             {} потоков и сила длины {}",
            multiply.workspace.partials.len(),
            multiply.workspace.threads(),
            multiply.workspace.force.len()
        )));
    }
    if distribution.elements.start > distribution.elements.end
        || distribution.elements.end > multiply.grid.n_x()
    {
        return Err(ProjectError::OutOfBounds(format!(
            "полоса {:?} выходит за пределы {} столбцов элементов",
            distribution.elements,
            multiply.grid.n_x()
        )));
    }

    distribution.check_halo_tail(multiply.local_of_global)?;
    if let Some(right) = &distribution.to_right {
        local_slots(right, multiply.local_of_global, 0..owned_len)?;
    }
    Ok(())
}

impl Distribution {
    /// distributed_action(multiply, parameters, element_action) -> Result<(), ProjectError>
    ///
    /// Прибавляет к своим ячейкам `v` сборку локального оператора `element_action`
    /// по прямоугольникам ранга: обмен поля, силы своих прямоугольников,
    /// возврат сил фиктивных узлов владельцу. `parameters` — итог проверки
    /// параметров оператора; ошибка у любого ранга останавливает все.
    pub(super) fn distributed_action(
        &self,
        multiply: &mut LocalMultiply<'_>,
        parameters: ProjectResult<()>,
        element_action: impl Fn(&Grid, usize, usize, &[f64; 16]) -> ProjectResult<[f64; 16]> + Sync,
    ) -> ProjectResult<()> {
        multiply.ctx.assert_thread();
        let started = time();
        let owned_len = self.owned.len();
        let checked = validate_action(self, multiply, parameters);
        let mut sync = time();
        agree_result(multiply.ctx, checked)?;
        sync = time() - sync;

        let mut exchange = time();
        self.exchange_halo(multiply.ctx, multiply.local_of_global, multiply.u)?;
        exchange = time() - exchange;

        let mut compute = time();
        let forces = element_forces(
            &ElementColumns {
                elements: self.elements.clone(),
                grid: multiply.grid,
                local_of_global: multiply.local_of_global,
                u: multiply.u,
            },
            owned_len,
            multiply.nthreads,
            multiply.workspace,
            element_action,
        );
        compute = time() - compute;
        let agreed = time();
        agree_result(multiply.ctx, forces)?;
        sync += time() - agreed;

        let returned = time();
        self.return_halo(
            multiply.ctx,
            multiply.local_of_global,
            &mut multiply.workspace.force,
        )?;
        exchange += time() - returned;

        let summed = time();
        for (output, contribution) in multiply.v[..owned_len]
            .iter_mut()
            .zip(&multiply.workspace.force[..owned_len])
        {
            *output += *contribution;
        }
        compute += time() - summed;

        let timing = &mut multiply.workspace.timing;
        timing.calls += 1;
        timing.compute += compute;
        timing.exchange += exchange;
        timing.sync += sync;
        timing.total += time() - started;
        Ok(())
    }

    /// distributed_bending(multiply, bending) -> Result<(), ProjectError>
    ///
    /// Прибавляет `K u` к своим ячейкам `v`: обмен поля, силы своих прямоугольников,
    /// возврат сил фиктивных узлов. `multiply.workspace` берётся из `prepare`
    /// с тем же `multiply.nthreads`.
    pub fn distributed_bending(
        &self,
        multiply: &mut LocalMultiply<'_>,
        bending: Bending,
    ) -> ProjectResult<()> {
        let Bending { flexural, nu } = bending;
        self.distributed_action(
            multiply,
            check_bending_material(bending),
            bending_element(flexural, nu),
        )
    }

    /// distributed_viscous(multiply, eta, bending) -> Result<(), ProjectError>
    ///
    /// Прибавляет `C_b u` к своим ячейкам `v`. Те же шаги, что у `distributed_bending`,
    /// сила прямоугольника — `element_viscous_action` с вязкостью `eta(x, y)`.
    /// Недопустимая вязкость в своём прямоугольнике останавливает все ранги.
    pub fn distributed_viscous(
        &self,
        multiply: &mut LocalMultiply<'_>,
        eta: &(impl Fn(f64, f64) -> f64 + Sync),
        bending: Bending,
    ) -> ProjectResult<()> {
        let Bending { flexural, nu } = bending;
        self.distributed_action(
            multiply,
            check_bending_material(bending),
            viscous_element(eta, flexural, nu),
        )
    }
}
