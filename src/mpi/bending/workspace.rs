//! Пул потоков, закрепление за ядрами и силы прямоугольников одного ранга.

use super::super::Context;
use super::action::ActionTiming;
use super::distribution::Distribution;
use crate::ReductionAndSolution::reduction::chunk_idx;
use crate::errors::{ProjectError, ProjectResult};
use crate::grid::Grid;
use mpi::collective::SystemOperation;
use mpi::traits::*;
use rayon::{ThreadPool, ThreadPoolBuilder};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::{Mutex, PoisonError};

/// Процессоры потоков одного ранга. Номера процессоров сравнимы только
/// при одинаковом `node`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RankCpus {
    /// Отпечаток имени узла.
    pub node: u64,
    pub cpus: Vec<usize>,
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
    /// Логический процессор потока `k` по данным ОС.
    cpus: Vec<usize>,
}

impl LocalWorkspace {
    /// Число потоков пула, равное числу кусков.
    pub fn threads(&self) -> usize {
        self.pool
            .as_ref()
            .map_or(0, ThreadPool::current_num_threads)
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

/// Столбцы прямоугольников ранга и поле `u`, из которого читаются их степени свободы.
// Эта структура была выделена, чтобы удобнее передавать аргументы в функции.
pub(super) struct ElementColumns<'a> {
    pub(super) elements: std::ops::Range<usize>,
    pub(super) grid: &'a Grid,
    pub(super) local_of_global: &'a [Option<usize>],
    pub(super) u: &'a [f64],
}

/// Силы прямоугольников одного куска. Пишет только в буфер, которого коснулся этот поток.
fn add_chunk(
    chunk: usize,
    columns: &ElementColumns<'_>,
    chunk_count: usize,
    partial: &mut [f64],
    element_action: &impl Fn(&Grid, usize, usize, &[f64; 16]) -> ProjectResult<[f64; 16]>,
) -> ProjectResult<()> {
    let local_len = columns.u.len();
    let n_columns = columns.elements.len();
    let element_count = n_columns * columns.grid.n_y();
    write_zeros(partial);
    for element in chunk_idx(chunk, element_count, chunk_count) {
        let i = columns.elements.start + element % n_columns;
        let j = element / n_columns;
        let global_dofs = columns.grid.element_dofs(i, j)?;
        let slots = local_degrees(columns.local_of_global, local_len, &global_dofs, i, j)?;
        let element_input = slots.map(|index| columns.u[index]);
        let force = element_action(columns.grid, i, j, &element_input)?;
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
pub(super) fn element_forces(
    columns: &ElementColumns<'_>,
    owned_len: usize,
    nthreads: usize,
    workspace: &mut LocalWorkspace,
    element_action: impl Fn(&Grid, usize, usize, &[f64; 16]) -> ProjectResult<[f64; 16]> + Sync,
) -> ProjectResult<()> {
    let n_columns = columns.elements.len();
    let element_count = n_columns * columns.grid.n_y();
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
            columns,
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
///
/// Первое касание держится на раздаче: кусок `k` обязан считать тот поток,
/// который закреплён за `k`-м ядром и первым записал буфер куска. `par_iter`
/// раздаёт работу перехватом и такого не обещает, а заводить закреплённые
/// потоки через `thread::scope` на каждое умножение значит мерить вместе
/// со счётом заведение и закрепление потоков.
/// `broadcast` запускает замыкание ровно один раз на каждом потоке пула
/// и передаёт его постоянный индекс.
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

/// Номер процессора по данным ОС.
///
/// Закрепление только запрещает остальные процессоры: поток может ещё
/// работать на старом. `yield_now` отдаёт системе остаток текущего кванта.
/// Когда она возвращает поток к работе, он уже стоит на разрешённом
/// процессоре, и только тогда спрашивается номер.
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
    let name = mpi::environment::processor_name().unwrap_or_default();
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    name.trim().hash(&mut hasher);
    hasher.finish()
}

impl Distribution {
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
