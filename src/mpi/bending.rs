//! Разрез пластины по рангам для умножения на `K` и на `C_b`.

use super::Context;
use crate::BfsAndGeometry::bending::element_bending_action;
use crate::BfsAndGeometry::viscous::{Rectangle, element_viscous_action};
use crate::ReductionAndSolution::reduction::chunk_idx;
use crate::errors::{ProjectError, ProjectResult};
use crate::grid::Grid;
use mpi::request::WaitGuard;
use mpi::traits::*;

/// Полоса ранга. Локальный вектор: сначала `owned`, затем `halo`.
pub struct Distribution {
    /// Столбцы прямоугольников, полуинтервал по `i`.
    pub elements: std::ops::Range<usize>,
    /// Свои неизвестные. Стыковой столбец принадлежит левому рангу.
    pub owned: Vec<usize>,
    /// Чужие неизвестные левого стыка.
    pub halo: Vec<usize>,
    /// Кто присылает ореол. `None`, если левого соседа нет.
    pub from_left: Option<NeighborDofs>,
    /// Кому отдать свой правый столбец. `None`, если правого соседа нет.
    pub to_right: Option<NeighborDofs>,
}

/// Буферы кусков. Выделяются один раз на все умножения.
pub struct LocalWorkspace {
    /// Буфер куска, длина `owned.len() + halo.len()`.
    pub partials: Vec<Vec<f64>>,
    /// Своя сила и хвост ореола.
    pub force: Vec<f64>,
}

/// Список неизвестных для одного соседа.
pub struct NeighborDofs {
    /// Ранг соседа.
    pub rank: i32,
    /// Глобальные номера в порядке передачи, по возрастанию.
    pub global: Vec<usize>,
}

/// Четыре неизвестных каждого узла в указанных столбцах, по строкам.
fn dofs_of_node_columns(
    grid: &Grid,
    node_columns: std::ops::RangeInclusive<usize>,
) -> ProjectResult<Vec<usize>> {
    let mut global_dofs = Vec::new();
    for row in 0..=grid.n_y() {
        for node_column in node_columns.clone() {
            global_dofs.extend(grid.node_dofs(node_column, row)?);
        }
    }
    Ok(global_dofs)
}

/// Места `neighbor.global` в локальном векторе. Каждое место обязано лежать в `allowed`.
fn local_slots(
    neighbor: &NeighborDofs,
    local_of_global: &[Option<usize>],
    allowed: std::ops::Range<usize>,
) -> ProjectResult<Vec<usize>> {
    neighbor
        .global
        .iter()
        .map(|&global| {
            local_of_global
                .get(global)
                .copied()
                .flatten()
                .filter(|index| allowed.contains(index))
                .ok_or_else(|| {
                    ProjectError::OutOfBounds(format!(
                        "глобальный номер {global} не отображается \
                         в локальный диапазон {allowed:?}"
                    ))
                })
        })
        .collect()
}

/// Непрерывная копия выбранных мест. Стыковой столбец в локальном векторе не подряд.
fn gather(local: &[f64], slots: &[usize]) -> Vec<f64> {
    slots.iter().map(|&index| local[index]).collect()
}

fn scatter(local: &mut [f64], slots: &[usize], values: &[f64]) {
    for (&index, &value) in slots.iter().zip(values) {
        local[index] = value;
    }
}

fn accumulate(local: &mut [f64], slots: &[usize], values: &[f64]) {
    for (&index, &value) in slots.iter().zip(values) {
        local[index] += value;
    }
}

/// Приём выставляется раньше отправки. Оба `WaitGuard` живут до конца области,
/// поэтому ожидание начинается, когда оба запроса уже есть.
fn exchange_buffers(
    ctx: &Context,
    recv_from: Option<i32>,
    send_to: Option<i32>,
    recv: &mut [f64],
    send: &[f64],
    tag: i32,
) {
    mpi::request::scope(|scope| {
        let receiving = recv_from.map(|rank| {
            WaitGuard::from(
                ctx.world
                    .process_at_rank(rank)
                    .immediate_receive_into_with_tag(scope, recv, tag),
            )
        });
        let sending = send_to.map(|rank| {
            WaitGuard::from(
                ctx.world
                    .process_at_rank(rank)
                    .immediate_send_with_tag(scope, send, tag),
            )
        });
        let _wait = (receiving, sending);
    });
}

fn check_bending_material(flexural: f64, nu: f64) -> ProjectResult<()> {
    if !flexural.is_finite() || flexural <= 0.0 || !(-1.0 < nu && nu < 0.5) {
        return Err(ProjectError::InvalidArgs(
            "D должно быть конечным и положительным, а nu лежать в (-1, 0.5)".into(),
        ));
    }

    Ok(())
}

/// Все ранги принимают одно решение о продолжении обмена.
fn agree_result<T>(ctx: &Context, local: ProjectResult<T>) -> ProjectResult<T> {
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

#[allow(clippy::too_many_arguments)]
fn validate_action(
    distribution: &Distribution,
    grid: &Grid,
    local_of_global: &[Option<usize>],
    u: &[f64],
    v: &[f64],
    workspace: &LocalWorkspace,
    nthreads: usize,
    parameters: ProjectResult<()>,
) -> ProjectResult<()> {
    parameters?;
    if nthreads == 0 {
        return Err(ProjectError::InvalidArgs(
            "число кусков должно быть положительным".into(),
        ));
    }

    let owned_len = distribution.owned.len();
    let local_len = owned_len + distribution.halo.len();
    if u.len() != local_len || v.len() != local_len || local_of_global.len() != grid.n_dofs() {
        return Err(ProjectError::DimensionMismatch(format!(
            "ожидались u и v длины {local_len} и таблица длины {}, \
             получены длины {}, {} и {}",
            grid.n_dofs(),
            u.len(),
            v.len(),
            local_of_global.len()
        )));
    }
    let chunk_count = nthreads.min(distribution.elements.len() * grid.n_y());
    let buffers_match = workspace.force.len() == local_len
        && workspace.partials.len() == chunk_count
        && workspace
            .partials
            .iter()
            .all(|partial| partial.len() == local_len);
    if !buffers_match {
        return Err(ProjectError::DimensionMismatch(format!(
            "рабочие буферы не совпадают с разрезом: ожидались {chunk_count} \
             кусков длины {local_len}, получены {} кусков и сила длины {}",
            workspace.partials.len(),
            workspace.force.len()
        )));
    }
    if distribution.elements.start > distribution.elements.end
        || distribution.elements.end > grid.n_x()
    {
        return Err(ProjectError::OutOfBounds(format!(
            "полоса {:?} выходит за пределы {} столбцов элементов",
            distribution.elements,
            grid.n_x()
        )));
    }

    if let Some(left) = &distribution.from_left {
        local_slots(left, local_of_global, owned_len..local_len)?;
    }
    if let Some(right) = &distribution.to_right {
        local_slots(right, local_of_global, 0..owned_len)?;
    }
    Ok(())
}

fn local_degrees(
    local_of_global: &[Option<usize>],
    local_len: usize,
    global_dofs: &[usize; 16],
    i: usize,
    j: usize,
) -> ProjectResult<[usize; 16]> {
    let mut slots = [0; 16];
    for (slot, &global) in slots.iter_mut().zip(global_dofs) {
        *slot = local_of_global
            .get(global)
            .copied()
            .flatten()
            .filter(|&index| index < local_len)
            .ok_or_else(|| {
                ProjectError::OutOfBounds(format!(
                    "у элемента ({i}, {j}) нет локального места \
                     для глобального номера {global}"
                ))
            })?;
    }
    Ok(slots)
}

/// Силы прямоугольников одного куска. Пишет только в буфер, которого коснулся этот поток.
#[allow(clippy::too_many_arguments)]
fn add_chunk(
    chunk: usize,
    elements: std::ops::Range<usize>,
    grid: &Grid,
    local_of_global: &[Option<usize>],
    u: &[f64],
    chunk_count: usize,
    partial: &mut [f64],
    element_action: &impl Fn(usize, usize, &[f64; 16]) -> ProjectResult<[f64; 16]>,
) -> ProjectResult<()> {
    let local_len = u.len();
    let columns = elements.len();
    let element_count = columns * grid.n_y();
    write_zeros(partial);
    for element in chunk_idx(chunk, element_count, chunk_count) {
        let i = elements.start + element % columns;
        let j = element / columns;
        let global_dofs = grid.element_dofs(i, j)?;
        let slots = local_degrees(local_of_global, local_len, &global_dofs, i, j)?;
        let element_input = slots.map(|index| u[index]);
        let force = element_action(i, j, &element_input)?;
        for (index, value) in slots.into_iter().zip(force) {
            partial[index] += value;
        }
    }
    Ok(())
}

/// Сумма кусков в своём отрезке `force`. Складывает поток, который этот отрезок записал.
fn reduce_chunk(force_chunk: &mut [f64], start: usize, partials: &[Vec<f64>]) {
    for (offset, slot) in force_chunk.iter_mut().enumerate() {
        let local = start + offset;
        let mut sum = 0.0;
        for partial in partials {
            sum += partial[local];
        }
        *slot = sum;
    }
}

/// Силы своих прямоугольников. MPI не вызывается: обмен к этому моменту уже завершён.
#[allow(clippy::too_many_arguments)]
fn element_forces(
    elements: std::ops::Range<usize>,
    grid: &Grid,
    local_of_global: &[Option<usize>],
    u: &[f64],
    owned_len: usize,
    nthreads: usize,
    workspace: &mut LocalWorkspace,
    element_action: impl Fn(usize, usize, &[f64; 16]) -> ProjectResult<[f64; 16]> + Sync,
) -> ProjectResult<()> {
    let columns = elements.len();
    let element_count = columns * grid.n_y();
    let chunk_count = nthreads.min(element_count);
    if chunk_count == 0 {
        return Ok(());
    }

    let cores = available_cores()?;
    let action = &element_action;
    std::thread::scope(|scope| {
        let mut workers = Vec::with_capacity(chunk_count);
        for (chunk, partial) in workspace.partials.iter_mut().enumerate() {
            let core = cores[chunk % cores.len()];
            let chunk_elements = elements.clone();
            workers.push(scope.spawn(move || -> ProjectResult<()> {
                pin_chunk(core, chunk)?;
                add_chunk(
                    chunk,
                    chunk_elements,
                    grid,
                    local_of_global,
                    u,
                    chunk_count,
                    partial,
                    action,
                )
            }));
        }
        join_results(workers)
    })?;

    let partials = &workspace.partials;
    std::thread::scope(|scope| {
        let (owned, halo) = workspace.force.split_at_mut(owned_len);
        let owned_parts = cut_chunks(owned, chunk_count);
        let mut workers = Vec::with_capacity(chunk_count);
        for (chunk, force_chunk) in owned_parts.into_iter().enumerate() {
            let core = cores[chunk % cores.len()];
            let start = chunk_idx(chunk, owned_len, chunk_count).start;
            workers.push(scope.spawn(move || -> ProjectResult<()> {
                pin_chunk(core, chunk)?;
                reduce_chunk(force_chunk, start, partials);
                Ok(())
            }));
        }
        reduce_chunk(halo, owned_len, partials);
        join_results(workers)
    })?;
    Ok(())
}

#[allow(clippy::same_item_push)]
fn touch_zeros(len: usize) -> Vec<f64> {
    let mut values = Vec::with_capacity(len);
    for _ in 0..len {
        values.push(0.0);
    }
    values
}

fn write_zeros(slots: &mut [f64]) {
    for slot in slots {
        *slot = 0.0;
    }
}

fn cut_chunks(values: &mut [f64], chunk_count: usize) -> Vec<&mut [f64]> {
    let n = values.len();
    let mut rest = values;
    let mut chunks = Vec::with_capacity(chunk_count);
    for chunk in 0..chunk_count {
        let width = chunk_idx(chunk, n, chunk_count).len();
        let (head, tail) = rest.split_at_mut(width);
        chunks.push(head);
        rest = tail;
    }
    chunks
}

fn pin_chunk(core: core_affinity::CoreId, chunk: usize) -> ProjectResult<()> {
    if core_affinity::set_for_current(core) {
        Ok(())
    } else {
        Err(ProjectError::InvalidArgs(format!(
            "не удалось закрепить кусок {chunk} за CPU {}",
            core.id
        )))
    }
}

fn available_cores() -> ProjectResult<Vec<core_affinity::CoreId>> {
    core_affinity::get_core_ids()
        .filter(|cores| !cores.is_empty())
        .ok_or_else(|| ProjectError::InvalidArgs("нет доступных логических процессоров".into()))
}

fn join_results<'scope, T>(
    workers: Vec<std::thread::ScopedJoinHandle<'scope, ProjectResult<T>>>,
) -> ProjectResult<Vec<T>> {
    workers
        .into_iter()
        .map(|worker| {
            worker
                .join()
                .map_err(|_| ProjectError::Numerical("рабочий поток завершился паникой".into()))?
        })
        .collect()
}

impl Distribution {
    /// new(grid, rank, nprocs) -> Result<Distribution, ProjectError>
    ///
    /// Делит столбцы элементов почти поровну, лишние отдаёт младшим рангам.
    /// Ранг без столбцов получает пустые списки. Стык узлов остаётся у левого ранга.
    pub fn new(grid: &Grid, rank: i32, nprocs: i32) -> ProjectResult<Self> {
        if nprocs <= 0 || rank < 0 || rank >= nprocs {
            return Err(ProjectError::InvalidArgs(format!(
                "недопустимый ранг {rank} при числе процессов {nprocs}"
            )));
        }

        let nx = grid.n_x();
        let n_strips = nx.min(nprocs as usize);
        let rank_index = rank as usize;

        if rank_index >= n_strips {
            return Ok(Self {
                elements: nx..nx,
                owned: Vec::new(),
                halo: Vec::new(),
                from_left: None,
                to_right: None,
            });
        }

        let columns_per_strip = nx / n_strips;
        let extra_columns = nx % n_strips;
        let start = rank_index * columns_per_strip + rank_index.min(extra_columns);
        let end = start + columns_per_strip + usize::from(rank_index < extra_columns);
        let first_owned = start + usize::from(rank_index > 0);
        let owned = dofs_of_node_columns(grid, first_owned..=end)?;

        let halo = if rank_index > 0 {
            dofs_of_node_columns(grid, start..=start)?
        } else {
            Vec::new()
        };

        let from_left = (rank_index > 0).then(|| NeighborDofs {
            rank: rank - 1,
            global: halo.clone(),
        });

        let to_right = if rank_index + 1 < n_strips {
            Some(NeighborDofs {
                rank: rank + 1,
                global: dofs_of_node_columns(grid, end..=end)?,
            })
        } else {
            None
        };

        Ok(Self {
            elements: start..end,
            owned,
            halo,
            from_left,
            to_right,
        })
    }

    /// local_of_global(n_dofs) -> Result<Vec<Option<usize>>, ProjectError>
    ///
    /// Место глобального номера в локальном векторе: свои с нуля, ореол следом.
    /// Повтор номера и номер вне `0..n_dofs` — ошибка.
    pub fn local_of_global(&self, n_dofs: usize) -> ProjectResult<Vec<Option<usize>>> {
        let mut table = vec![None; n_dofs];

        for (local, &global) in self.owned.iter().chain(&self.halo).enumerate() {
            let slot = table.get_mut(global).ok_or_else(|| {
                ProjectError::OutOfBounds(format!(
                    "глобальный номер {global} вне диапазона 0..{n_dofs}"
                ))
            })?;

            if slot.is_some() {
                return Err(ProjectError::InvalidArgs(format!(
                    "глобальный номер {global} встречается в разрезе дважды"
                )));
            }

            *slot = Some(local);
        }

        Ok(table)
    }

    /// exchange_halo(ctx, local_of_global, local) -> Result<(), ProjectError>
    ///
    /// Отдаёт правому соседу значения стыка и пишет принятый ореол в хвост `local`.
    /// Метка `31`. Вызов делает поток, создавший `Context`.
    pub fn exchange_halo(
        &self,
        ctx: &Context,
        local_of_global: &[Option<usize>],
        local: &mut [f64],
    ) -> ProjectResult<()> {
        const HALO_TAG: i32 = 31;

        ctx.assert_thread();

        let owned_len = self.owned.len();
        let expected = owned_len + self.halo.len();
        if local.len() != expected {
            return Err(ProjectError::DimensionMismatch(format!(
                "ожидалось {expected} локальных значений, получено {}",
                local.len()
            )));
        }

        if self.from_left.is_none() && self.to_right.is_none() {
            return Ok(());
        }

        let send_slots = match &self.to_right {
            Some(right) => local_slots(right, local_of_global, 0..owned_len)?,
            None => Vec::new(),
        };
        let recv_slots = match &self.from_left {
            Some(left) => local_slots(left, local_of_global, owned_len..expected)?,
            None => Vec::new(),
        };

        let send = gather(local, &send_slots);
        let mut recv = vec![0.0_f64; recv_slots.len()];
        exchange_buffers(
            ctx,
            self.from_left.as_ref().map(|left| left.rank),
            self.to_right.as_ref().map(|right| right.rank),
            &mut recv,
            &send,
            HALO_TAG,
        );
        scatter(local, &recv_slots, &recv);
        Ok(())
    }

    /// return_halo(ctx, local_of_global, local) -> Result<(), ProjectError>
    ///
    /// Возвращает силы ореола владельцу и прибавляет их к его ячейкам.
    /// Метка `32`. Свои силы при этом не затираются.
    pub fn return_halo(
        &self,
        ctx: &Context,
        local_of_global: &[Option<usize>],
        local: &mut [f64],
    ) -> ProjectResult<()> {
        const RETURN_TAG: i32 = 32;

        ctx.assert_thread();

        let owned_len = self.owned.len();
        let expected = owned_len + self.halo.len();
        if local.len() != expected {
            return Err(ProjectError::DimensionMismatch(format!(
                "ожидалось {expected} локальных значений, получено {}",
                local.len()
            )));
        }

        if self.from_left.is_none() && self.to_right.is_none() {
            return Ok(());
        }

        let send_slots = match &self.from_left {
            Some(left) => local_slots(left, local_of_global, owned_len..expected)?,
            None => Vec::new(),
        };
        let recv_slots = match &self.to_right {
            Some(right) => local_slots(right, local_of_global, 0..owned_len)?,
            None => Vec::new(),
        };

        let send = gather(local, &send_slots);
        let mut recv = vec![0.0_f64; recv_slots.len()];
        exchange_buffers(
            ctx,
            self.to_right.as_ref().map(|right| right.rank),
            self.from_left.as_ref().map(|left| left.rank),
            &mut recv,
            &send,
            RETURN_TAG,
        );
        accumulate(local, &recv_slots, &recv);

        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn distributed_action(
        &self,
        ctx: &Context,
        grid: &Grid,
        local_of_global: &[Option<usize>],
        u: &mut [f64],
        v: &mut [f64],
        workspace: &mut LocalWorkspace,
        nthreads: usize,
        parameters: ProjectResult<()>,
        element_action: impl Fn(usize, usize, &[f64; 16]) -> ProjectResult<[f64; 16]> + Sync,
    ) -> ProjectResult<()> {
        ctx.assert_thread();
        let owned_len = self.owned.len();
        agree_result(
            ctx,
            validate_action(
                self,
                grid,
                local_of_global,
                u,
                v,
                workspace,
                nthreads,
                parameters,
            ),
        )?;
        self.exchange_halo(ctx, local_of_global, u)?;

        agree_result(
            ctx,
            element_forces(
                self.elements.clone(),
                grid,
                local_of_global,
                u,
                owned_len,
                nthreads,
                workspace,
                element_action,
            ),
        )?;
        self.return_halo(ctx, local_of_global, &mut workspace.force)?;
        for (output, contribution) in v[..owned_len].iter_mut().zip(&workspace.force[..owned_len]) {
            *output += *contribution;
        }
        Ok(())
    }

    /// distributed_bending(ctx, grid, local_of_global, flexural, nu, u, v, workspace, nthreads)
    /// -> Result<(), ProjectError>
    ///
    /// Прибавляет `K u` к своим ячейкам `v`: обмен поля, силы своих прямоугольников,
    /// возврат сил ореола. `workspace` берётся из `prepare` с тем же `nthreads`.
    #[allow(clippy::too_many_arguments)]
    pub fn distributed_bending(
        &self,
        ctx: &Context,
        grid: &Grid,
        local_of_global: &[Option<usize>],
        flexural: f64,
        nu: f64,
        u: &mut [f64],
        v: &mut [f64],
        workspace: &mut LocalWorkspace,
        nthreads: usize,
    ) -> ProjectResult<()> {
        self.distributed_action(
            ctx,
            grid,
            local_of_global,
            u,
            v,
            workspace,
            nthreads,
            check_bending_material(flexural, nu),
            |i, j, values| {
                element_bending_action(grid.h_xi(i)?, grid.h_yi(j)?, flexural, nu, values)
            },
        )
    }

    /// distributed_viscous(ctx, grid, local_of_global, flexural, nu, u, v, workspace, nthreads)
    /// -> Result<(), ProjectError>
    ///
    /// Прибавляет `C_b u` к своим ячейкам `v`. Те же шаги, что у `distributed_bending`,
    /// сила прямоугольника — `element_viscous_action`, `η(x) = 0.02 (1 + x / L_x)`.
    #[allow(clippy::too_many_arguments)]
    pub fn distributed_viscous(
        &self,
        ctx: &Context,
        grid: &Grid,
        local_of_global: &[Option<usize>],
        flexural: f64,
        nu: f64,
        u: &mut [f64],
        v: &mut [f64],
        workspace: &mut LocalWorkspace,
        nthreads: usize,
    ) -> ProjectResult<()> {
        let lx = grid.lx();
        let parameters = check_bending_material(flexural, nu).and_then(|()| {
            if lx.is_finite() && lx > 0.0 {
                Ok(())
            } else {
                Err(ProjectError::InvalidArgs(
                    "длина пластины L_x должна быть конечной и положительной".into(),
                ))
            }
        });

        self.distributed_action(
            ctx,
            grid,
            local_of_global,
            u,
            v,
            workspace,
            nthreads,
            parameters,
            |i, j, values| {
                let rectangle = Rectangle::from_grid(grid, i, j)?;
                element_viscous_action(rectangle, lx, flexural, nu, values)
            },
        )
    }

    /// prepare(grid, nthreads) -> Result<LocalWorkspace, ProjectError>
    ///
    /// Один раз записывает нули в буферы кусков. Поток куска закреплён за своим
    /// процессором и дальше сам обнуляет и заполняет свой буфер.
    pub fn prepare(&self, grid: &Grid, nthreads: usize) -> ProjectResult<LocalWorkspace> {
        if nthreads == 0 {
            return Err(ProjectError::InvalidArgs(
                "число кусков должно быть положительным".into(),
            ));
        }

        let element_count = self.elements.len() * grid.n_y();
        let chunk_count = nthreads.min(element_count);

        if chunk_count == 0 {
            return Ok(LocalWorkspace {
                partials: Vec::new(),
                force: Vec::new(),
            });
        }

        let cores = available_cores()?;

        let owned_len = self.owned.len();
        let local_len = owned_len + self.halo.len();
        let mut force = vec![0.0; local_len];

        let partials = std::thread::scope(|scope| {
            let (owned, halo) = force.split_at_mut(owned_len);
            let owned_parts = cut_chunks(owned, chunk_count);
            let mut workers = Vec::with_capacity(chunk_count);

            for (chunk, force_chunk) in owned_parts.into_iter().enumerate() {
                let core = cores[chunk % cores.len()];
                workers.push(scope.spawn(move || -> ProjectResult<Vec<f64>> {
                    pin_chunk(core, chunk)?;
                    write_zeros(force_chunk);
                    Ok(touch_zeros(local_len))
                }));
            }

            write_zeros(halo);
            join_results(workers)
        })?;

        Ok(LocalWorkspace { partials, force })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::errors::ProjectError;

    fn stage_one() -> Grid {
        Grid::new(&[0.0, 0.2, 0.5, 0.8, 1.0], &[0.0, 0.25, 0.5, 0.75, 1.0]).unwrap()
    }

    #[test]
    fn two_and_three_ranks_match_the_guide() {
        let grid = stage_one();
        let rank0 = Distribution::new(&grid, 0, 2).unwrap();
        let rank1 = Distribution::new(&grid, 1, 2).unwrap();
        assert_eq!(rank0.elements, 0..2);
        assert_eq!(rank0.owned.len(), 60);
        assert!(rank0.halo.is_empty());
        assert!(rank0.from_left.is_none());
        assert_eq!(
            rank0.to_right.as_ref().map(|neighbor| neighbor.rank),
            Some(1)
        );
        assert_eq!(rank1.elements, 2..4);
        assert_eq!(rank1.owned.len(), 40);
        assert_eq!(rank1.halo.len(), 20);
        assert_eq!(
            rank1
                .from_left
                .as_ref()
                .map(|neighbor| neighbor.global.clone()),
            Some(rank1.halo.clone())
        );
        let element_dofs = grid.element_dofs(2, 0).unwrap();
        assert!(
            element_dofs[0..4]
                .iter()
                .all(|dof| rank1.halo.contains(dof))
        );
        assert!(
            element_dofs[4..8]
                .iter()
                .all(|dof| rank1.owned.contains(dof))
        );
        assert!(
            element_dofs[8..12]
                .iter()
                .all(|dof| rank1.owned.contains(dof))
        );
        assert!(
            element_dofs[12..16]
                .iter()
                .all(|dof| rank1.halo.contains(dof))
        );
        let mut every_owned_dof = rank0.owned.clone();
        every_owned_dof.extend(rank1.owned.iter().copied());
        every_owned_dof.sort_unstable();
        every_owned_dof.dedup();
        assert_eq!(every_owned_dof.len(), grid.n_dofs());

        let ranks: Vec<_> = (0..3)
            .map(|rank| Distribution::new(&grid, rank, 3).unwrap())
            .collect();
        assert_eq!(ranks[0].elements, 0..2);
        assert_eq!(ranks[1].elements, 2..3);
        assert_eq!(ranks[2].elements, 3..4);
        assert_eq!(ranks[1].halo, ranks[0].to_right.as_ref().unwrap().global);
        assert_eq!(ranks[2].halo, ranks[1].to_right.as_ref().unwrap().global);
        assert!(Distribution::new(&grid, 3, 3).is_err());
        assert!(Distribution::new(&grid, 4, 5).unwrap().owned.is_empty());
    }

    #[test]
    fn local_slots_follow_owned_then_halo() {
        let grid = stage_one();
        let rank1 = Distribution::new(&grid, 1, 2).unwrap();
        let table = rank1.local_of_global(grid.n_dofs()).unwrap();
        assert_eq!(table.len(), grid.n_dofs());
        for (local, &global) in rank1.owned.iter().enumerate() {
            assert_eq!(table[global], Some(local));
        }
        for (local, &global) in rank1.halo.iter().enumerate() {
            assert_eq!(table[global], Some(rank1.owned.len() + local));
        }
        let filled = table.iter().filter(|slot| slot.is_some()).count();
        assert_eq!(filled, rank1.owned.len() + rank1.halo.len());
        let element_dofs = grid.element_dofs(2, 0).unwrap();
        assert!(table[element_dofs[0]].unwrap() >= rank1.owned.len());
        assert!(table[element_dofs[4]].unwrap() < rank1.owned.len());
    }

    #[test]
    fn prepare_keeps_one_buffer_per_chunk() {
        let grid = stage_one();
        let rank1 = Distribution::new(&grid, 1, 2).unwrap();
        let workspace = rank1.prepare(&grid, 3).unwrap();
        let chunks = 3.min(rank1.elements.len() * grid.n_y());
        let local_len = rank1.owned.len() + rank1.halo.len();
        assert_eq!(workspace.partials.len(), chunks);
        assert!(workspace.partials.iter().all(|partial| {
            partial.len() == local_len && partial.iter().all(|value| *value == 0.0)
        }));
        assert_eq!(workspace.force.len(), local_len);
        assert!(workspace.force.iter().all(|value| *value == 0.0));

        let idle = Distribution::new(&grid, 4, 5).unwrap();
        let empty = idle.prepare(&grid, 2).unwrap();
        assert!(empty.partials.is_empty());
        assert!(empty.force.is_empty());
        assert!(rank1.prepare(&grid, 0).is_err());
    }

    #[test]
    fn halo_messages_move_the_interface_and_check_the_vectors() {
        let ctx = Context::initialize().expect("MPI");
        let grid = stage_one();
        let dist = Distribution::new(&grid, ctx.rank(), ctx.size()).unwrap();
        let table = dist.local_of_global(grid.n_dofs()).unwrap();

        let mut too_long = vec![0.0; dist.owned.len() + dist.halo.len() + 1];
        let length_error = dist.exchange_halo(&ctx, &table, &mut too_long);

        let owned_len = 1;
        let outside_owned = Distribution {
            elements: 0..0,
            owned: vec![0],
            halo: vec![1],
            from_left: None,
            to_right: Some(NeighborDofs {
                rank: ctx.rank(),
                global: vec![0],
            }),
        };
        let mut outside_local = vec![0.0, 0.0];
        let outside_owned_error =
            outside_owned.exchange_halo(&ctx, &[Some(owned_len), Some(0)], &mut outside_local);

        let missing = Distribution {
            elements: 0..0,
            owned: vec![0],
            halo: vec![1],
            from_left: Some(NeighborDofs {
                rank: ctx.rank(),
                global: vec![1],
            }),
            to_right: None,
        };
        let mut missing_local = vec![0.0, 0.0];
        let missing_error = missing.exchange_halo(&ctx, &[Some(0), None], &mut missing_local);

        let mut local = vec![-1.0; dist.owned.len() + dist.halo.len()];
        for (slot, &global) in dist.owned.iter().enumerate() {
            local[slot] = global as f64;
        }
        let exchanged = dist.exchange_halo(&ctx, &table, &mut local);

        let mut force_too_long = vec![0.0; dist.owned.len() + dist.halo.len() + 1];
        let force_length_error = dist.return_halo(&ctx, &table, &mut force_too_long);

        let outside_halo = Distribution {
            elements: 0..0,
            owned: vec![0],
            halo: vec![1],
            from_left: Some(NeighborDofs {
                rank: ctx.rank(),
                global: vec![1],
            }),
            to_right: None,
        };
        let mut outside_halo_local = vec![0.0, 0.0];
        let outside_halo_error =
            outside_halo.return_halo(&ctx, &[Some(1), Some(0)], &mut outside_halo_local);

        let force_outside_owned = Distribution {
            elements: 0..0,
            owned: vec![0],
            halo: vec![1],
            from_left: None,
            to_right: Some(NeighborDofs {
                rank: ctx.rank(),
                global: vec![0],
            }),
        };
        let mut force_owned_local = vec![0.0, 0.0];
        let force_outside_owned_error =
            force_outside_owned.return_halo(&ctx, &[Some(1), Some(0)], &mut force_owned_local);

        let force_missing = Distribution {
            elements: 0..0,
            owned: vec![0],
            halo: vec![1],
            from_left: Some(NeighborDofs {
                rank: ctx.rank(),
                global: vec![1],
            }),
            to_right: None,
        };
        let mut force_missing_local = vec![0.0, 0.0];
        let force_missing_error =
            force_missing.return_halo(&ctx, &[Some(0), None], &mut force_missing_local);

        const OWN: f64 = 10.0;
        let mut force = vec![0.0; dist.owned.len() + dist.halo.len()];
        for value in force.iter_mut().take(dist.owned.len()) {
            *value = OWN;
        }
        for (offset, &global) in dist.halo.iter().enumerate() {
            force[dist.owned.len() + offset] = global as f64;
        }
        let returned = dist.return_halo(&ctx, &table, &mut force);
        let owned = dist.owned.clone();
        let halo = dist.halo.clone();
        let interface = dist.to_right.as_ref().map(|right| right.global.clone());
        let actions_match = distributed_actions_match_serial(&ctx, &grid);
        drop(ctx);

        assert!(matches!(
            length_error,
            Err(ProjectError::DimensionMismatch(_))
        ));
        assert!(matches!(
            outside_owned_error,
            Err(ProjectError::OutOfBounds(_))
        ));
        assert!(matches!(missing_error, Err(ProjectError::OutOfBounds(_))));
        exchanged.unwrap();
        for (slot, &global) in owned.iter().enumerate() {
            assert_eq!(local[slot], global as f64);
        }
        for (offset, &global) in halo.iter().enumerate() {
            assert_eq!(local[owned.len() + offset], global as f64);
        }

        assert!(matches!(
            force_length_error,
            Err(ProjectError::DimensionMismatch(_))
        ));
        assert!(matches!(
            outside_halo_error,
            Err(ProjectError::OutOfBounds(_))
        ));
        assert!(matches!(
            force_outside_owned_error,
            Err(ProjectError::OutOfBounds(_))
        ));
        assert!(matches!(
            force_missing_error,
            Err(ProjectError::OutOfBounds(_))
        ));
        returned.unwrap();
        for (slot, &global) in owned.iter().enumerate() {
            let expected = match &interface {
                Some(globals) if globals.binary_search(&global).is_ok() => OWN + global as f64,
                _ => OWN,
            };
            assert_eq!(force[slot], expected);
        }
        for (offset, &global) in halo.iter().enumerate() {
            assert_eq!(force[owned.len() + offset], global as f64);
        }
        assert!(actions_match);
    }

    fn distributed_actions_match_serial(ctx: &Context, grid: &Grid) -> bool {
        let dist = Distribution::new(grid, ctx.rank(), ctx.size()).unwrap();
        let table = dist.local_of_global(grid.n_dofs()).unwrap();
        let global_u: Vec<f64> = (0..grid.n_dofs())
            .map(|index| ((index * 7 + 3) % 11) as f64 - 5.0)
            .collect();
        let mut serial_bending = vec![0.0; grid.n_dofs()];
        crate::BfsAndGeometry::bending::bending_action(
            grid,
            1.0,
            0.3,
            &global_u,
            &mut serial_bending,
            1,
        )
        .unwrap();
        let mut serial_viscous = vec![0.0; grid.n_dofs()];
        crate::BfsAndGeometry::viscous::viscous_action(
            grid,
            1.0,
            0.3,
            &global_u,
            &mut serial_viscous,
            1,
        )
        .unwrap();

        let mut ok = true;
        for &nthreads in &[1usize, 3] {
            ok &= matches_serial(
                &dist,
                grid,
                &table,
                &global_u,
                &serial_bending,
                nthreads,
                |u, v, workspace, threads| {
                    dist.distributed_bending(ctx, grid, &table, 1.0, 0.3, u, v, workspace, threads)
                },
            );
            ok &= matches_serial(
                &dist,
                grid,
                &table,
                &global_u,
                &serial_viscous,
                nthreads,
                |u, v, workspace, threads| {
                    dist.distributed_viscous(ctx, grid, &table, 1.0, 0.3, u, v, workspace, threads)
                },
            );
        }

        let mut u = scatter_global(&dist, &table, &global_u);
        let mut v = vec![0.0; dist.owned.len() + dist.halo.len()];
        let mut empty = LocalWorkspace {
            partials: Vec::new(),
            force: Vec::new(),
        };
        ok &= dist
            .distributed_bending(ctx, grid, &table, 1.0, 0.3, &mut u, &mut v, &mut empty, 0)
            .is_err();
        ctx.allreduce_sum(if ok { 0.0 } else { 1.0 }) == 0.0
    }

    fn scatter_global(dist: &Distribution, table: &[Option<usize>], global: &[f64]) -> Vec<f64> {
        let mut local = vec![0.0; dist.owned.len() + dist.halo.len()];
        for (index, &value) in global.iter().enumerate() {
            if let Some(slot) = table[index] {
                local[slot] = value;
            }
        }
        local
    }

    fn matches_serial(
        dist: &Distribution,
        grid: &Grid,
        table: &[Option<usize>],
        global_u: &[f64],
        serial: &[f64],
        nthreads: usize,
        mut action: impl FnMut(&mut [f64], &mut [f64], &mut LocalWorkspace, usize) -> ProjectResult<()>,
    ) -> bool {
        let mut u = scatter_global(dist, table, global_u);
        let mut v = vec![1.0; dist.owned.len() + dist.halo.len()];
        let mut workspace = match dist.prepare(grid, nthreads) {
            Ok(workspace) => workspace,
            Err(_) => return false,
        };
        if action(&mut u, &mut v, &mut workspace, nthreads).is_err() {
            return false;
        }
        let owned_matches = dist.owned.iter().enumerate().all(|(slot, &global)| {
            let want = 1.0 + serial[global];
            let scale = 1.0_f64.max(want.abs());
            (v[slot] - want).abs() <= 1e-7 * scale
        });
        let halo_kept = v.iter().skip(dist.owned.len()).all(|value| *value == 1.0);
        owned_matches && halo_kept
    }
}
