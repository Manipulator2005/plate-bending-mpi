//! Пул потоков, закрепление за ядрами и силы прямоугольников одного ранга.

use super::action::ActionTiming;
use super::distribution::Distribution;
use crate::DistributedOperatorsAndCheckpoint::LocalWorkspace as ElementBuffers;
use crate::ReductionAndSolution::reduction::chunk_idx;
use crate::errors::{ProjectError, ProjectResult};
use crate::grid::Grid;
use crate::mpi::Context;
use crate::parallel::ParallelContext;
use mpi::collective::SystemOperation;
use mpi::traits::*;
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
    pub(crate) buffers: ElementBuffers,
    /// Свои силы и силы фиктивных узлов в хвосте.
    pub force: Vec<f64>,
    /// Время умножений этого ранга, накопленное с последнего сброса.
    pub timing: ActionTiming,
    /// Поток `k` закреплён за своим процессором и всегда считает кусок `k`.
    /// `None`, если у ранга нет прямоугольников.
    pool: Option<ParallelContext>,
    /// Логический процессор потока `k` по данным ОС.
    cpus: Vec<usize>,
}

impl LocalWorkspace {
    /// Число потоков, обрабатывающих непустые куски этой полосы.
    pub fn threads(&self) -> usize {
        self.pool
            .as_ref()
            .map_or(0, |pool| self.buffers.partials.len().min(pool.nthreads()))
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
                    "нет локального места \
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
        buffers,
        force,
        pool,
        ..
    } = workspace;
    let Some(pool) = pool.as_ref() else {
        return Ok(());
    };

    buffers.fill_mapped(
        columns.grid,
        columns.elements.clone(),
        columns.u.split_at(owned_len),
        |dofs| local_degrees(columns.local_of_global, columns.u.len(), &dofs),
        &element_action,
        pool,
    )?;
    let partials = &buffers.partials;
    let (owned, halo) = force.split_at_mut(owned_len);
    let force_slots = lock_each(cut_chunks(owned, chunk_count).into_iter());
    pool.on_chunks(chunk_count, |chunk| {
        let start = chunk_idx(chunk, owned_len, chunk_count).start;
        reduce_chunk(&mut take(&force_slots[chunk]), start, partials);
        Ok(())
    })?;
    reduce_chunk(halo, owned_len, partials);
    Ok(())
}

/// Отрезки кусков для `on_chunks`: поток `k` берёт только отрезок `k`, поэтому замки не спорят.
fn lock_each<'a>(slices: impl Iterator<Item = &'a mut [f64]>) -> Vec<Mutex<&'a mut [f64]>> {
    slices.map(Mutex::new).collect()
}

fn take<'g, 'a>(slot: &'g Mutex<&'a mut [f64]>) -> std::sync::MutexGuard<'g, &'a mut [f64]> {
    slot.lock().unwrap_or_else(PoisonError::into_inner)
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

/// Отпечаток имени узла: номера процессоров разных узлов сравнивать нельзя.
fn node_key() -> u64 {
    use std::hash::{Hash, Hasher};
    let name = mpi::environment::processor_name().unwrap_or_default();
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    name.trim().hash(&mut hasher);
    hasher.finish()
}

impl Distribution {
    /// Для самостоятельного запуска. При наличии пула используйте prepare_in_pool.
    pub fn prepare(&self, grid: &Grid, nthreads: usize) -> ProjectResult<LocalWorkspace> {
        if nthreads == 0 {
            return Err(ProjectError::InvalidArgs(
                "число потоков должно быть положительным".into(),
            ));
        }
        let chunks = nthreads.min(self.elements.len() * grid.n_y());
        self.prepare_in_pool(grid, &ParallelContext::new(chunks.max(1))?)
    }

    /// Буферы принадлежат переданному пулу. Копия контекста разделяет его потоки.
    pub fn prepare_in_pool(
        &self,
        grid: &Grid,
        pool: &ParallelContext,
    ) -> ProjectResult<LocalWorkspace> {
        if self.elements.start > self.elements.end || self.elements.end > grid.n_x() {
            return Err(ProjectError::OutOfBounds("полоса вне сетки".into()));
        }
        let buffers =
            ElementBuffers::for_strip(grid, self.elements.start, self.elements.len(), pool)?;
        let chunk_count = buffers.partials.len();
        let owned_len = self.owned.len();
        let local_len = owned_len + self.halo.len();
        if buffers.partials.iter().any(|part| part.len() != local_len)
            || (chunk_count == 0 && local_len != 0)
        {
            return Err(ProjectError::DimensionMismatch(
                "размеры полосы и буферов не совпадают".into(),
            ));
        }
        #[cfg(target_os = "linux")]
        let cpus = pool.cpus(chunk_count)?;
        #[cfg(not(target_os = "linux"))]
        let cpus = Vec::new();
        let mut force = vec![0.0; local_len];
        let (owned, halo) = force.split_at_mut(owned_len);
        let force_slots = lock_each(cut_chunks(owned, chunk_count).into_iter());
        pool.on_chunks(chunk_count, |chunk| {
            write_zeros(&mut take(&force_slots[chunk]));
            Ok(())
        })?;
        drop(force_slots);
        write_zeros(halo);

        Ok(LocalWorkspace {
            buffers,
            force,
            timing: ActionTiming::default(),
            pool: (chunk_count > 0).then(|| pool.clone()),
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
        assert_eq!(workspace.buffers.partials.len(), chunks);
        assert!(workspace.buffers.partials.iter().all(|partial| {
            partial.len() == local_len && partial.iter().all(|value| *value == 0.0)
        }));
        assert_eq!(workspace.force.len(), local_len);
        assert!(workspace.force.iter().all(|value| *value == 0.0));
        assert_eq!(workspace.timing, ActionTiming::default());
        assert_eq!(workspace.threads(), chunks);

        let idle = Distribution::new(&grid, 4, 5).unwrap();
        let empty = idle.prepare(&grid, 2).unwrap();
        assert!(empty.buffers.partials.is_empty());
        assert!(empty.force.is_empty());
        assert_eq!(empty.threads(), 0);
        assert!(rank1.prepare(&grid, 0).is_err());
    }

    #[test]
    fn chunk_runs_on_the_same_thread_every_time() {
        let grid = stage_one();
        let rank1 = Distribution::new(&grid, 1, 2).unwrap();
        let original = ParallelContext::new(4).unwrap();
        let workspace = rank1.prepare_in_pool(&grid, &original).unwrap();
        let pool = workspace.pool.as_ref().unwrap();
        let chunk_count = workspace.threads();
        assert_eq!(
            original
                .on_chunks(chunk_count, |_| Ok(std::thread::current().id()))
                .unwrap(),
            pool.on_chunks(chunk_count, |_| Ok(std::thread::current().id()))
                .unwrap()
        );
        let who = || {
            pool.on_chunks(chunk_count, |chunk| {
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
}
