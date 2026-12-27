//! Переиспользуемые буферы для сборки сил на полосе одного ранга.

use super::distributed::split_grid;
use super::distributed_operator::owned_node_columns;
use crate::errors::{ProjectError, ProjectResult};
use crate::grid::Grid;
use crate::parallel::ParallelContext;
use rayon::prelude::*;

/// Во всех векторах сначала идут свои степени свободы, затем левый ореол.
pub struct LocalWorkspace {
    /// Отдельный вектор вкладов для каждого куска элементов.
    pub partials: Vec<Vec<f64>>,
}

impl LocalWorkspace {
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
        let chunks = pool.nthreads().min(width * grid.n_y());
        if chunks == 0 {
            return Ok(Self {
                partials: Vec::new(),
            });
        }

        let owned = owned_node_columns(start, width).len();
        let halo = usize::from(start > 0);
        let len = (owned + halo) * grid.column_dofs();

        Ok(pool.install(|| {
            // Каждый задействованный поток инициализирует свой буфер.
            let mut partials = rayon::broadcast(|worker| {
                if worker.index() < chunks {
                    let mut values = Vec::with_capacity(len);
                    values.resize(len, 0.0);
                    values
                } else {
                    Vec::new()
                }
            });
            partials.truncate(chunks);

            Self { partials }
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
