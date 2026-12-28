//! Переиспользуемые буферы для сборки сил на полосе одного ранга.

use super::ElementOperator;
use super::distributed::split_grid;
use super::distributed_operator::owned_node_columns;
use crate::errors::{ProjectError, ProjectResult};
use crate::grid::Grid;
use crate::parallel::ParallelContext;
use rayon::prelude::*;
use std::ops::Range;
use std::sync::Mutex;
use std::thread::{self, ThreadId};

/// Во всех векторах сначала идут свои степени свободы, затем левый ореол.
pub struct LocalWorkspace {
    /// Отдельный вектор вкладов для каждого куска элементов.
    pub partials: Vec<Vec<f64>>,
    /// Потоки, которые первыми записали данные в соответствующие буферы.
    owners: Vec<ThreadId>,
}

impl LocalWorkspace {
    /// Заполнить вклады элементов полосы `start..start + width` без вызовов MPI.
    /// Нужен тот же пул, что и в `prepare`. Левый столбец уже принят.
    /// После ошибки оператора заполните все буферы заново до редукции.
    pub fn fill_partials(
        &mut self,
        grid: &Grid,
        strip: Range<usize>,
        u: &[f64],
        left_column: &[f64],
        operator: &ElementOperator<'_>,
        pool: &ParallelContext,
    ) -> ProjectResult<()> {
        if strip.start > strip.end || strip.end > grid.n_x() {
            return Err(ProjectError::OutOfBounds(format!(
                "Полоса {strip:?} вне сетки"
            )));
        }
        let columns = owned_node_columns(strip.start, strip.len());
        let owned = columns.len() * grid.column_dofs();
        let halo = (columns.start - strip.start) * grid.column_dofs();
        let elements = strip.len() * grid.n_y();
        let chunks = self.partials.len();
        if u.len() != owned
            || left_column.len() != halo
            || chunks != self.owners.len()
            || chunks != elements.min(pool.nthreads())
            || self.partials.iter().any(|p| p.len() != owned + halo)
        {
            return Err(ProjectError::DimensionMismatch(
                "Размеры входных векторов или partials не соответствуют полосе и пулу".into(),
            ));
        }
        if chunks == 0 {
            return Ok(());
        }

        // Нумерация в partial: сначала свои узлы по строкам, затем левый стык.
        let local_slot = |global: usize| {
            let node = global / 4;
            let x = node % grid.x_lines().len();
            let y = node / grid.x_lines().len();
            if x < columns.start {
                owned + 4 * y + global % 4
            } else {
                4 * (y * columns.len() + (x - columns.start)) + global % 4
            }
        };
        self.fill_mapped(
            grid,
            strip,
            (u, left_column),
            |dofs| Ok(dofs.map(local_slot)),
            operator,
            pool,
        )
    }

    /// Один алгоритм для вычисляемой нумерации StripExchange и таблицы Distribution.
    pub(crate) fn fill_mapped(
        &mut self,
        grid: &Grid,
        strip: Range<usize>,
        (u, left_column): (&[f64], &[f64]),
        slots_for: impl Fn([usize; 16]) -> ProjectResult<[usize; 16]> + Sync,
        operator: &ElementOperator<'_>,
        pool: &ParallelContext,
    ) -> ProjectResult<()> {
        let elements = strip.len() * grid.n_y();
        let chunks = self.owners.len();
        let owned = u.len();
        // broadcast принимает общую ссылку на замыкание. Каждый поток берёт
        // только свой изменяемый срез один раз на весь диапазон элементов.
        let buffers: Vec<_> = self
            .partials
            .iter_mut()
            .map(|p| Mutex::new(p.as_mut_slice()))
            .collect();
        pool.on_chunks(chunks, |chunk| {
            if thread::current().id() != self.owners[chunk] {
                return Err(ProjectError::InvalidArgs(
                    "Для заполнения partials нужен пул, переданный в prepare".into(),
                ));
            }
            let mut partial = buffers[chunk].lock().expect("буфер захватывается один раз");
            partial.fill(0.0);
            let start = chunk * elements / chunks;
            let end = (chunk + 1) * elements / chunks;
            for element in start..end {
                let i = strip.start + element / grid.n_y();
                let j = element % grid.n_y();
                let slots = slots_for(grid.element_dofs(i, j)?)?;
                let input = slots.map(|k| {
                    if k < owned {
                        u[k]
                    } else {
                        left_column[k - owned]
                    }
                });
                let forces = operator(grid, i, j, &input)?;
                for (k, force) in slots.into_iter().zip(forces) {
                    partial[k] += force;
                }
            }
            Ok(())
        })?;
        Ok(())
    }

    /// Сложить готовые вклады кусков, перезаписав оба выходных вектора.
    /// Первые `force.len()` значений каждого куска принадлежат рангу,
    /// остальные — левому соседу.
    pub fn reduce_into(
        &self,
        force: &mut [f64],
        force_left: &mut [f64],
        pool: &ParallelContext,
    ) -> ProjectResult<()> {
        let len = force.len() + force_left.len();
        if (self.partials.is_empty() && len != 0)
            || self.partials.iter().any(|partial| partial.len() != len)
        {
            return Err(ProjectError::DimensionMismatch(format!(
                "Ожидались буферы вкладов длины {len}"
            )));
        }

        pool.install(|| {
            force
                .par_iter_mut()
                .chain(force_left.par_iter_mut())
                .enumerate()
                .for_each(|(i, value)| {
                    *value = self.partials.iter().map(|partial| partial[i]).sum();
                });
        });
        Ok(())
    }

    /// Подготовить буферы один раз до начала умножений, без вызовов MPI.
    pub fn prepare(
        grid: &Grid,
        rank: i32,
        size: i32,
        pool: &ParallelContext,
    ) -> ProjectResult<Self> {
        if rank < 0 || rank >= size {
            return Err(ProjectError::InvalidArgs(format!(
                "Недопустимый ранг {rank} при числе процессов {size}"
            )));
        }
        let (start, width) = split_grid(rank as usize, size as usize, grid);
        Self::for_strip(grid, start, width, pool)
    }

    pub(crate) fn for_strip(
        grid: &Grid,
        start: usize,
        width: usize,
        pool: &ParallelContext,
    ) -> ProjectResult<Self> {
        let chunks = pool.nthreads().min(width * grid.n_y());
        if chunks == 0 {
            return Ok(Self {
                partials: Vec::new(),
                owners: Vec::new(),
            });
        }

        let owned = owned_node_columns(start, width).len();
        let halo = usize::from(start > 0);
        let len = (owned + halo) * grid.column_dofs();

        let buffers = pool.on_chunks(chunks, |_| {
            let mut values = vec![0.0; len];
            // Первое касание: calloc может дать лениво выделенные страницы.
            // Реальная запись нужна даже при уже нулевом значении.
            for value in &mut values {
                // SAFETY: value — уникальная ссылка на элемент этого вектора.
                unsafe { std::ptr::write_volatile(value, 0.0) };
            }
            Ok((thread::current().id(), values))
        })?;
        let (owners, partials) = buffers.into_iter().unzip();
        Ok(Self { partials, owners })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_worker_fills_its_own_buffer_on_every_call() {
        let grid = Grid::new(&[0., 1., 2., 3.], &[0., 1., 2.]).unwrap();
        let u = vec![0.0; grid.n_dofs()];
        for threads in [1, 3, 8] {
            let pool = ParallelContext::new(threads).unwrap();
            let mut ws = LocalWorkspace::prepare(&grid, 0, 1, &pool).unwrap();
            let owners = ws.owners.clone();
            let chunks = owners.len();
            for _ in 0..8 {
                ws.fill_partials(
                    &grid,
                    0..3,
                    &u,
                    &[],
                    &|_, i, j, _| {
                        let element = i * 2 + j;
                        let chunk = element * chunks / 6;
                        assert_eq!(thread::current().id(), owners[chunk]);
                        Ok([(chunk + 1) as f64; 16])
                    },
                    &pool,
                )
                .unwrap();
                for (chunk, partial) in ws.partials.iter().enumerate() {
                    let expected = 16 * (6 / chunks) * (chunk + 1);
                    assert_eq!(partial.iter().sum::<f64>(), expected as f64);
                }
            }
        }
    }

    #[test]
    fn rejects_another_pool_of_the_same_size() {
        let grid = Grid::new(&[0., 1., 2.], &[0., 1.]).unwrap();
        let pool = ParallelContext::new(2).unwrap();
        let other = ParallelContext::new(2).unwrap();
        let mut ws = LocalWorkspace::prepare(&grid, 0, 1, &pool).unwrap();
        let u = vec![1.0; grid.n_dofs()];
        let result = ws.fill_partials(&grid, 0..2, &u, &[], &|_, _, _, x| Ok(*x), &other);
        assert!(matches!(result, Err(ProjectError::InvalidArgs(_))));
        assert!(ws.partials.iter().flatten().all(|&x| x == 0.0));
    }

    #[test]
    fn parallel_assembly_matches_serial_on_uneven_strips() {
        let grid = Grid::new(&[0., 1., 2., 3., 4., 5.], &[0., 1., 2., 3.]).unwrap();
        let field: Vec<_> = (1..=grid.n_dofs()).map(|k| k as f64).collect();
        let operator = |_: &Grid, i: usize, j: usize, x: &[f64; 16]| {
            Ok(std::array::from_fn(|k| {
                x[(k + 1) % 16] * (1 + i + 5 * j) as f64
            }))
        };
        for (rank, strip, owned, halo) in [(0, 0..3, 0..4, 0..0), (1, 3..5, 4..6, 3..4)] {
            // Эталон собираем в глобальной нумерации без локальных индексов.
            let mut expected = vec![0.0; grid.n_dofs()];
            for i in strip.clone() {
                for j in 0..grid.n_y() {
                    let dofs = grid.element_dofs(i, j).unwrap();
                    let forces = operator(&grid, i, j, &dofs.map(|k| field[k])).unwrap();
                    for (k, force) in dofs.into_iter().zip(forces) {
                        expected[k] += force;
                    }
                }
            }
            let extract = |v: &[f64], cols: Range<usize>| {
                v.chunks_exact(4 * grid.x_lines().len())
                    .flat_map(|row| &row[4 * cols.start..4 * cols.end])
                    .copied()
                    .collect::<Vec<_>>()
            };
            let u = extract(&field, owned.clone());
            let left = extract(&field, halo.clone());
            for threads in [1, 4] {
                let pool = ParallelContext::new(threads).unwrap();
                let mut ws = LocalWorkspace::prepare(&grid, rank, 2, &pool).unwrap();
                let mut force = vec![0.0; u.len()];
                let mut force_left = vec![0.0; left.len()];
                for _ in 0..2 {
                    ws.fill_partials(&grid, strip.clone(), &u, &left, &operator, &pool)
                        .unwrap();
                    ws.reduce_into(&mut force, &mut force_left, &pool).unwrap();
                    assert_eq!(force, extract(&expected, owned.clone()));
                    assert_eq!(force_left, extract(&expected, halo.clone()));
                }
            }
        }
    }

    #[test]
    fn fill_checks_sizes_skips_idle_ranks_and_propagates_errors() {
        let grid = Grid::new(&[0., 1., 2.], &[0., 1.]).unwrap();
        let pool = ParallelContext::new(3).unwrap();
        let fail = |_: &Grid, _: usize, _: usize, _: &[f64; 16]| {
            Err(ProjectError::Numerical("ошибка элемента".into()))
        };
        let mut idle = LocalWorkspace::prepare(&grid, 2, 3, &pool).unwrap();
        idle.fill_partials(&grid, 2..2, &[], &[], &fail, &pool)
            .unwrap();
        let mut ws = LocalWorkspace::prepare(&grid, 1, 3, &pool).unwrap();
        let col = vec![0.0; grid.column_dofs()];
        assert!(matches!(
            ws.fill_partials(&grid, 1..2, &col, &[], &fail, &pool),
            Err(ProjectError::DimensionMismatch(_))
        ));
        assert!(matches!(
            ws.fill_partials(&grid, 1..2, &col, &col, &fail, &pool),
            Err(ProjectError::Numerical(_))
        ));
    }

    #[test]
    fn reduces_owned_and_left_forces_without_accumulating_previous_results() {
        let grid = Grid::new(&[0., 1., 2., 3., 4.], &[0., 1.]).unwrap();
        let pool = ParallelContext::new(2).unwrap();
        for rank in [0, 1] {
            let mut ws = LocalWorkspace::prepare(&grid, rank, 2, &pool).unwrap();
            for (i, value) in ws.partials[0].iter_mut().enumerate() {
                *value = i as f64;
            }
            ws.partials[1].fill(2.0);
            let mut force = vec![f64::NAN; (3 - rank as usize) * grid.column_dofs()];
            let mut left = vec![f64::NAN; rank as usize * grid.column_dofs()];
            for _ in 0..2 {
                ws.reduce_into(&mut force, &mut left, &pool).unwrap();
                for (i, value) in force.iter().chain(&left).enumerate() {
                    assert_eq!(*value, i as f64 + 2.0);
                }
            }
        }
    }

    #[test]
    fn rejects_malformed_partials_before_writing_outputs() {
        let grid = Grid::new(&[0., 1., 2.], &[0., 1.]).unwrap();
        let pool = ParallelContext::new(2).unwrap();
        let mut ws = LocalWorkspace::prepare(&grid, 0, 1, &pool).unwrap();
        ws.partials[1].pop();
        let mut force = vec![7.0; grid.n_dofs()];
        assert!(ws.reduce_into(&mut force, &mut [], &pool).is_err());
        assert!(force.iter().all(|&x| x == 7.0));
    }

    #[test]
    fn prepares_owned_and_halo_buffers_in_the_selected_pool() {
        let grid = Grid::new(&[0., 1., 2., 3., 4., 5.], &[0., 1., 2.]).unwrap();
        let pool = ParallelContext::new(3).unwrap();
        let outer = ParallelContext::new(1).unwrap();
        // Полосы ширины 3 и 2. Вторая включает левый ореол.
        for (rank, columns) in [(0, 4), (1, 3)] {
            let ws = outer
                .install(|| LocalWorkspace::prepare(&grid, rank, 2, &pool))
                .unwrap();
            assert_eq!(ws.partials.len(), 3);
            for buffer in &ws.partials {
                assert_eq!(buffer.len(), columns * grid.column_dofs());
                assert!(buffer.iter().all(|&x| x == 0.0));
            }
        }
    }

    #[test]
    fn limits_buffers_to_elements_and_handles_idle_ranks() {
        let grid = Grid::new(&[0., 1., 2.], &[0., 1.]).unwrap();
        let pool = ParallelContext::new(4).unwrap();
        let active = LocalWorkspace::prepare(&grid, 1, 3, &pool).unwrap();
        assert_eq!(active.partials.len(), 1);
        assert_eq!(active.partials[0].len(), 2 * grid.column_dofs());
        let idle = LocalWorkspace::prepare(&grid, 2, 3, &pool).unwrap();
        assert!(idle.partials.is_empty());
        idle.reduce_into(&mut [], &mut [], &pool).unwrap();
        for (rank, size) in [(-1, 2), (0, 0), (2, 2)] {
            assert!(LocalWorkspace::prepare(&grid, rank, size, &pool).is_err());
        }
    }
}
