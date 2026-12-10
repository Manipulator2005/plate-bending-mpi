//! Разрез пластины по рангам для умножения на `K` и на `C_b`.

use super::Context;
use crate::BfsAndGeometry::bending::element_bending_action;
use crate::BfsAndGeometry::viscous::{Rectangle, element_viscous_action};
use crate::ReductionAndSolution::reduction::chunk_idx;
use crate::errors::{ProjectError, ProjectResult};
use crate::grid::Grid;
use mpi::collective::SystemOperation;
use mpi::environment::time;
use mpi::request::WaitGuard;
use mpi::traits::*;
use rayon::{ThreadPool, ThreadPoolBuilder};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::{Mutex, PoisonError};

/// Полоса ранга. Локальный вектор: сначала `owned`, затем `halo`.
pub struct Distribution {
    /// Столбцы прямоугольников, полуинтервал по `i`.
    pub elements: std::ops::Range<usize>,
    /// Свои неизвестные. Стыковой столбец принадлежит левому рангу.
    pub owned: Vec<usize>,
    /// Чужие неизвестные левого стыка.
    pub halo: Vec<usize>,
    /// Кто присылает значения фиктивных узлов. `None`, если левого соседа нет.
    pub from_left: Option<NeighborDofs>,
    /// Кому отдать свой правый столбец. `None`, если правого соседа нет.
    pub to_right: Option<NeighborDofs>,
}

/// Буферы кусков и пул потоков. Создаются один раз на все умножения.
pub struct LocalWorkspace {
    /// Буфер куска, длина `owned.len() + halo.len()`.
    pub partials: Vec<Vec<f64>>,
    /// Свои силы и силы фиктивных узлов в хвосте.
    pub force: Vec<f64>,
    /// Время умножений этого ранга, накопленное с последнего сброса.
    pub timing: ActionTiming,
    /// Поток `k` закреплён за своим процессором и всегда считает кусок `k`.
    /// `None`, если у ранга нет прямоугольников.
    pool: Option<ThreadPool>,
    /// Логический процессор потока `k` по данным ОС (`sched_getcpu`).
    cpus: Vec<usize>,
}

impl LocalWorkspace {
    /// Число потоков пула, равное числу кусков.
    pub fn threads(&self) -> usize {
        self.pool
            .as_ref()
            .map_or(0, ThreadPool::current_num_threads)
    }

    /// Логические процессоры, за которыми закреплены потоки кусков, по порядку кусков.
    pub fn cpus(&self) -> &[usize] {
        &self.cpus
    }

    /// cpus_over_ranks(ctx, width) -> Vec<RankCpus>
    ///
    /// Узел и процессоры потоков каждого ранга, по рангам. `width` — одно и то же
    /// на всех рангах число не меньше числа кусков, обычно `nthreads`.
    /// Коллективный вызов, его делают все ранги.
    pub fn cpus_over_ranks(&self, ctx: &Context, width: usize) -> ProjectResult<Vec<RankCpus>> {
        ctx.assert_thread();
        let fits = i32::from(self.cpus.len() <= width);
        let mut all_fit = 0;
        ctx.world
            .all_reduce_into(&fits, &mut all_fit, SystemOperation::min());
        if all_fit == 0 {
            return Err(ProjectError::InvalidArgs(format!(
                "у одного из рангов потоков больше, чем {width}"
            )));
        }

        let mut row = vec![u64::MAX; width + 1];
        row[0] = node_key();
        for (slot, &cpu) in row[1..].iter_mut().zip(&self.cpus) {
            *slot = cpu as u64;
        }
        let mut rows = vec![0_u64; row.len() * ctx.size() as usize];
        ctx.world.all_gather_into(&row[..], &mut rows[..]);
        Ok(rows
            .chunks(row.len())
            .map(|row| RankCpus {
                node: row[0],
                cpus: row[1..]
                    .iter()
                    .take_while(|&&cpu| cpu != u64::MAX)
                    .map(|&cpu| cpu as usize)
                    .collect(),
            })
            .collect())
    }
}

/// Процессоры потоков одного ранга. Номера процессоров сравнимы только
/// при одинаковом `node`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RankCpus {
    /// Отпечаток имени узла.
    pub node: u64,
    pub cpus: Vec<usize>,
}

/// Время умножений одного ранга в секундах по `MPI_Wtime`.
///
/// `exchange` — передача значений фиктивных узлов и возврат их сил, включая ожидание соседа.
/// `sync` — согласование успешности проверок и элементного счёта между рангами;
/// здесь быстрые ранги ждут самого медленного.
/// `compute` — силы своих прямоугольников и их сложение в `v`.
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
fn exchange_buffers<T: Equivalence>(
    ctx: &Context,
    recv_from: Option<i32>,
    send_to: Option<i32>,
    recv: &mut [T],
    send: &[T],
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
        && workspace.threads() == chunk_count
        && workspace
            .partials
            .iter()
            .all(|partial| partial.len() == local_len);
    if !buffers_match {
        return Err(ProjectError::DimensionMismatch(format!(
            "рабочие буферы не совпадают с разрезом: ожидались {chunk_count} \
             кусков длины {local_len} и столько же потоков, получены {} кусков, \
             {} потоков и сила длины {}",
            workspace.partials.len(),
            workspace.threads(),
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
    let LocalWorkspace {
        partials,
        force,
        pool,
        ..
    } = workspace;
    let Some(pool) = pool.as_ref() else {
        return Ok(());
    };

    let partial_slots = lock_each(partials.iter_mut().map(Vec::as_mut_slice));
    on_each_chunk(pool, |chunk| {
        add_chunk(
            chunk,
            elements.clone(),
            grid,
            local_of_global,
            u,
            chunk_count,
            &mut take(&partial_slots[chunk]),
            &element_action,
        )
    })?;

    let partials = partials.as_slice();
    let (owned, halo) = force.split_at_mut(owned_len);
    let force_slots = lock_each(cut_chunks(owned, chunk_count).into_iter());
    on_each_chunk(pool, |chunk| {
        let start = chunk_idx(chunk, owned_len, chunk_count).start;
        reduce_chunk(&mut take(&force_slots[chunk]), start, partials);
        Ok(())
    })?;
    reduce_chunk(halo, owned_len, partials);
    Ok(())
}

/// Выполнить `work(k)` на потоке `k` пула, по одному разу на каждом потоке.
/// Паника потока возвращается ошибкой, чтобы её увидели остальные ранги.
fn on_each_chunk<T: Send>(
    pool: &ThreadPool,
    work: impl Fn(usize) -> ProjectResult<T> + Sync,
) -> ProjectResult<Vec<T>> {
    pool.broadcast(|context| {
        catch_unwind(AssertUnwindSafe(|| work(context.index()))).unwrap_or_else(|_| {
            Err(ProjectError::Numerical(
                "рабочий поток завершился паникой".into(),
            ))
        })
    })
    .into_iter()
    .collect()
}

/// Отрезки кусков для `on_each_chunk`: поток `k` берёт только отрезок `k`, поэтому замки не спорят.
fn lock_each<'a>(slices: impl Iterator<Item = &'a mut [f64]>) -> Vec<Mutex<&'a mut [f64]>> {
    slices.map(Mutex::new).collect()
}

fn take<'g, 'a>(slot: &'g Mutex<&'a mut [f64]>) -> std::sync::MutexGuard<'g, &'a mut [f64]> {
    slot.lock().unwrap_or_else(PoisonError::into_inner)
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

unsafe extern "C" {
    /// Логический процессор, на котором сейчас выполняется поток, или `-1`.
    safe fn sched_getcpu() -> std::ffi::c_int;
}

/// Процессор по данным ОС. Перенос на новый процессор случается при возврате
/// из системного вызова, поэтому номер спрашивается после уступки кванта.
fn observed_cpu() -> Option<usize> {
    for _ in 0..1000 {
        std::thread::yield_now();
        if let Ok(cpu) = usize::try_from(sched_getcpu()) {
            return Some(cpu);
        }
    }
    None
}

/// Закрепляет поток за `core` и возвращает процессор, который подтвердила ОС.
fn pin_chunk(core: core_affinity::CoreId, chunk: usize) -> ProjectResult<usize> {
    if !core_affinity::set_for_current(core) {
        return Err(ProjectError::InvalidArgs(format!(
            "не удалось закрепить кусок {chunk} за CPU {}",
            core.id
        )));
    }
    match observed_cpu() {
        Some(cpu) if cpu == core.id => Ok(cpu),
        observed => Err(ProjectError::InvalidArgs(format!(
            "кусок {chunk} закреплён за CPU {}, а ОС сообщает {observed:?}",
            core.id
        ))),
    }
}

/// Номера из списка процессоров ядра Linux вида `0-3,32-35`.
fn parse_cpu_list(text: &str) -> Option<Vec<usize>> {
    let mut cpus = Vec::new();
    for part in text.trim().split(',').filter(|part| !part.is_empty()) {
        match part.split_once('-') {
            Some((first, last)) => cpus.extend(first.parse::<usize>().ok()?..=last.parse().ok()?),
            None => cpus.push(part.parse().ok()?),
        }
    }
    Some(cpus)
}

/// Логические процессоры того же физического ядра, что и `cpu`, включая его самого.
fn thread_siblings(cpu: usize) -> Option<Vec<usize>> {
    let path = format!("/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list");
    parse_cpu_list(&std::fs::read_to_string(path).ok()?)
}

/// По одному логическому процессору на физическое ядро: первый из маски процесса.
/// Процессор, о соседях которого ОС не сообщает, считается отдельным ядром.
fn one_per_core(logical: &[core_affinity::CoreId]) -> Vec<core_affinity::CoreId> {
    let mut taken = std::collections::HashSet::new();
    logical
        .iter()
        .copied()
        .filter(|core| {
            let siblings = thread_siblings(core.id).unwrap_or_else(|| vec![core.id]);
            let first = siblings.into_iter().min().unwrap_or(core.id);
            taken.insert(first)
        })
        .collect()
}

/// Процессоры для кусков. Если физических ядер в маске хватает на все куски,
/// каждый кусок получает своё ядро; иначе берутся все логические процессоры маски.
fn chunk_cores(chunk_count: usize) -> ProjectResult<Vec<core_affinity::CoreId>> {
    let mut logical = core_affinity::get_core_ids()
        .filter(|cores| !cores.is_empty())
        .ok_or_else(|| ProjectError::InvalidArgs("нет доступных логических процессоров".into()))?;
    logical.sort_by_key(|core| core.id);
    let physical = one_per_core(&logical);
    Ok(if physical.len() >= chunk_count {
        physical
    } else {
        logical
    })
}

/// Отпечаток имени узла: номера процессоров разных узлов сравнивать нельзя.
fn node_key() -> u64 {
    use std::hash::{Hash, Hasher};
    let name = std::fs::read_to_string("/proc/sys/kernel/hostname").unwrap_or_default();
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    name.trim().hash(&mut hasher);
    hasher.finish()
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
    /// Место глобального номера в локальном векторе: свои с нуля, фиктивные узлы следом.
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

    /// connect(ctx, grid) -> Result<Distribution, ProjectError>
    ///
    /// Разрез этого ранга, сверенный с соседями через `exchange_lists`.
    /// Вызывается один раз до умножений; дальше передаются только значения.
    pub fn connect(ctx: &Context, grid: &Grid) -> ProjectResult<Self> {
        let distribution = agree_result(ctx, Self::new(grid, ctx.rank(), ctx.size()))?;
        distribution.exchange_lists(ctx)?;
        Ok(distribution)
    }

    /// exchange_lists(ctx) -> Result<(), ProjectError>
    ///
    /// Каждый ранг отправляет левому соседу номера своих фиктивных узлов — то, что ему
    /// нужно, — сначала длину, затем список. Владелец сверяет принятый список
    /// со своим `to_right`: ошибка у любого ранга останавливает все. Метки `33` и `34`.
    pub fn exchange_lists(&self, ctx: &Context) -> ProjectResult<()> {
        const LENGTH_TAG: i32 = 33;
        const LIST_TAG: i32 = 34;

        ctx.assert_thread();
        let needed: Vec<u64> = self
            .from_left
            .as_ref()
            .map(|left| left.global.iter().map(|&global| global as u64).collect())
            .unwrap_or_default();
        let send_to = self.from_left.as_ref().map(|left| left.rank);
        let recv_from = self.to_right.as_ref().map(|right| right.rank);

        let mut length = [0_u64];
        let needed_length = [needed.len() as u64];
        exchange_buffers(
            ctx,
            recv_from,
            send_to,
            &mut length,
            &needed_length,
            LENGTH_TAG,
        );
        let mut requested = vec![0_u64; length[0] as usize];
        exchange_buffers(ctx, recv_from, send_to, &mut requested, &needed, LIST_TAG);

        let checked = match &self.to_right {
            Some(right)
                if right
                    .global
                    .iter()
                    .map(|&global| global as u64)
                    .ne(requested) =>
            {
                Err(ProjectError::InvalidArgs(format!(
                    "ранг {} просит не те номера, которые этот ранг собирается ему отправлять",
                    right.rank
                )))
            }
            _ => Ok(()),
        };
        agree_result(ctx, checked)
    }

    /// relative_difference(ctx, local, reference) -> Result<f64, ProjectError>
    ///
    /// Наибольшая по всем рангам разность своих ячеек `local` и глобального
    /// вектора `reference`, делённая на `max(1, наибольший модуль)`.
    /// Ореол не сравнивается. Коллективный вызов, его делают все ранги.
    pub fn relative_difference(
        &self,
        ctx: &Context,
        local: &[f64],
        reference: &[f64],
    ) -> ProjectResult<f64> {
        ctx.assert_thread();
        let checked = if local.len() < self.owned.len()
            || self.owned.iter().any(|&global| global >= reference.len())
        {
            Err(ProjectError::DimensionMismatch(format!(
                "для сравнения нужно не меньше {} локальных значений и эталон \
                 со всеми своими номерами, получено {} и {}",
                self.owned.len(),
                local.len(),
                reference.len()
            )))
        } else {
            Ok(())
        };
        agree_result(ctx, checked)?;

        let mut largest = [0.0_f64, 1.0_f64];
        for (&value, &global) in local.iter().zip(&self.owned) {
            let want = reference[global];
            let difference = (value - want).abs();
            largest[0] = if difference.is_nan() {
                f64::INFINITY
            } else {
                largest[0].max(difference)
            };
            largest[1] = largest[1].max(value.abs()).max(want.abs());
        }
        let mut max = [0.0; 2];
        ctx.world
            .all_reduce_into(&largest[..], &mut max[..], SystemOperation::max());
        Ok(max[0] / max[1])
    }

    /// exchange_halo(ctx, local_of_global, local) -> Result<(), ProjectError>
    ///
    /// Отдаёт правому соседу значения стыка и пишет принятые фиктивные узлы в хвост `local`.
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
    /// Возвращает силы фиктивных узлов владельцу и прибавляет их к его ячейкам.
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
        let started = time();
        let owned_len = self.owned.len();
        let checked = validate_action(
            self,
            grid,
            local_of_global,
            u,
            v,
            workspace,
            nthreads,
            parameters,
        );
        let mut sync = time();
        agree_result(ctx, checked)?;
        sync = time() - sync;

        let mut exchange = time();
        self.exchange_halo(ctx, local_of_global, u)?;
        exchange = time() - exchange;

        let mut compute = time();
        let forces = element_forces(
            self.elements.clone(),
            grid,
            local_of_global,
            u,
            owned_len,
            nthreads,
            workspace,
            element_action,
        );
        compute = time() - compute;
        let agreed = time();
        agree_result(ctx, forces)?;
        sync += time() - agreed;

        let returned = time();
        self.return_halo(ctx, local_of_global, &mut workspace.force)?;
        exchange += time() - returned;

        let summed = time();
        for (output, contribution) in v[..owned_len].iter_mut().zip(&workspace.force[..owned_len]) {
            *output += *contribution;
        }
        compute += time() - summed;

        let timing = &mut workspace.timing;
        timing.calls += 1;
        timing.compute += compute;
        timing.exchange += exchange;
        timing.sync += sync;
        timing.total += time() - started;
        Ok(())
    }

    /// distributed_bending(ctx, grid, local_of_global, flexural, nu, u, v, workspace, nthreads)
    /// -> Result<(), ProjectError>
    ///
    /// Прибавляет `K u` к своим ячейкам `v`: обмен поля, силы своих прямоугольников,
    /// возврат сил фиктивных узлов. `workspace` берётся из `prepare` с тем же `nthreads`.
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

    /// distributed_viscous(ctx, grid, local_of_global, eta, flexural, nu, u, v, workspace, nthreads)
    /// -> Result<(), ProjectError>
    ///
    /// Прибавляет `C_b u` к своим ячейкам `v`. Те же шаги, что у `distributed_bending`,
    /// сила прямоугольника — `element_viscous_action` с вязкостью `eta(x, y)`.
    /// Недопустимая вязкость в своём прямоугольнике останавливает все ранги.
    #[allow(clippy::too_many_arguments)]
    pub fn distributed_viscous(
        &self,
        ctx: &Context,
        grid: &Grid,
        local_of_global: &[Option<usize>],
        eta: &(impl Fn(f64, f64) -> f64 + Sync),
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
                let rectangle = Rectangle::from_grid(grid, i, j)?;
                element_viscous_action(rectangle, eta, flexural, nu, values)
            },
        )
    }

    /// prepare(grid, nthreads) -> Result<LocalWorkspace, ProjectError>
    ///
    /// Заводит пул Rayon по потоку на кусок и один раз закрепляет поток `k`
    /// за `k`-м физическим ядром маски процесса, по одному логическому процессору
    /// на ядро. Закрепление сверяется с `sched_getcpu`. Затем каждый поток первым
    /// записывает нули в свой буфер и свой отрезок силы. Пул живёт вместе
    /// с `LocalWorkspace`, поэтому умножения больше не заводят и не закрепляют потоков.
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
                timing: ActionTiming::default(),
                pool: None,
                cpus: Vec::new(),
            });
        }

        let cores = chunk_cores(chunk_count)?;
        let pool = ThreadPoolBuilder::new()
            .num_threads(chunk_count)
            .thread_name(|chunk| format!("plate-chunk-{chunk}"))
            .build()
            .map_err(|error| {
                ProjectError::InvalidArgs(format!("не удалось завести пул потоков: {error}"))
            })?;
        let cpus = on_each_chunk(&pool, |chunk| pin_chunk(cores[chunk % cores.len()], chunk))?;

        let owned_len = self.owned.len();
        let local_len = owned_len + self.halo.len();
        let partials = on_each_chunk(&pool, |_| Ok(touch_zeros(local_len)))?;

        let mut force = vec![0.0; local_len];
        let (owned, halo) = force.split_at_mut(owned_len);
        let force_slots = lock_each(cut_chunks(owned, chunk_count).into_iter());
        on_each_chunk(&pool, |chunk| {
            write_zeros(&mut take(&force_slots[chunk]));
            Ok(())
        })?;
        drop(force_slots);
        write_zeros(halo);

        Ok(LocalWorkspace {
            partials,
            force,
            timing: ActionTiming::default(),
            pool: Some(pool),
            cpus,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
        assert_eq!(workspace.timing, ActionTiming::default());
        assert_eq!(workspace.threads(), chunks);

        let idle = Distribution::new(&grid, 4, 5).unwrap();
        let empty = idle.prepare(&grid, 2).unwrap();
        assert!(empty.partials.is_empty());
        assert!(empty.force.is_empty());
        assert_eq!(empty.threads(), 0);
        assert!(rank1.prepare(&grid, 0).is_err());
    }

    #[test]
    fn chunk_runs_on_the_same_thread_every_time() {
        let grid = stage_one();
        let rank1 = Distribution::new(&grid, 1, 2).unwrap();
        let workspace = rank1.prepare(&grid, 3).unwrap();
        let pool = workspace.pool.as_ref().unwrap();
        let who = || {
            on_each_chunk(pool, |chunk| {
                let thread = std::thread::current();
                Ok((thread.id(), thread.name().map(str::to_owned), chunk))
            })
            .unwrap()
        };
        let first = who();
        assert_eq!(first, who());
        for (chunk, (_, name, index)) in first.iter().enumerate() {
            assert_eq!(*index, chunk);
            assert_eq!(
                name.as_deref(),
                Some(format!("plate-chunk-{chunk}").as_str())
            );
        }
    }

    #[test]
    fn cpu_lists_are_read_like_the_kernel_writes_them() {
        assert_eq!(parse_cpu_list("0,32\n"), Some(vec![0, 32]));
        assert_eq!(parse_cpu_list("0-2,32-33"), Some(vec![0, 1, 2, 32, 33]));
        assert_eq!(parse_cpu_list("5"), Some(vec![5]));
        assert_eq!(parse_cpu_list("0-x"), None);
    }

    #[test]
    fn chunks_sit_on_distinct_cores_confirmed_by_the_os() {
        let grid = stage_one();
        let rank1 = Distribution::new(&grid, 1, 2).unwrap();
        let workspace = rank1.prepare(&grid, 2).unwrap();
        let cpus = workspace.cpus();
        assert_eq!(cpus.len(), workspace.threads());
        let logical = core_affinity::get_core_ids().unwrap();
        if one_per_core(&logical).len() >= cpus.len() {
            let mut cores: Vec<_> = cpus
                .iter()
                .map(|&cpu| {
                    thread_siblings(cpu)
                        .and_then(|list| list.into_iter().min())
                        .unwrap_or(cpu)
                })
                .collect();
            cores.sort_unstable();
            cores.dedup();
            assert_eq!(cores.len(), cpus.len());
        }
    }

    #[test]
    fn panic_in_a_chunk_becomes_an_error() {
        let pool = ThreadPoolBuilder::new().num_threads(2).build().unwrap();
        let result = on_each_chunk(&pool, |chunk| {
            if chunk == 1 {
                panic!("кусок 1");
            }
            Ok(chunk)
        });
        assert!(matches!(result, Err(ProjectError::Numerical(_))));
    }
}
