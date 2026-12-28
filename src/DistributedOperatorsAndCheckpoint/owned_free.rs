//! Свободные степени свободы на узлах своего ранга.
//!
//! Полный кусок полосы содержит и закреплённые шарниром номера. PCG работает
//! только со свободными: [`OwnedFree`] раскладывает короткий вектор в кусок
//! полосы и собирает его обратно. Чужой левый столбец сюда не входит:
//! его узлы принадлежат левому рангу.

use std::ops::Range;

use crate::ElementalFormsOfLoadAndSupport::bc::BoundaryMask;
use crate::errors::{ProjectError, ProjectResult};
use crate::grid::Grid;
use crate::mpi::Context;

use super::distributed::split_grid;
use super::distributed_operator::owned_node_columns;

/// Свободные неизвестные среди узлов, принадлежащих рангу.
pub struct OwnedFree {
    /// Локальные индексы в куске полосы (`u`/`v`).
    local_indices: Vec<usize>,
    /// Длина этого куска: узлы ранга × четыре компоненты.
    owned_len: usize,
}

impl OwnedFree {
    /// Отобрать свободные номера маски среди узлов текущего ранга.
    pub fn new(grid: &Grid, ctx: &Context, mask: &BoundaryMask) -> ProjectResult<Self> {
        Self::from_rank(grid, ctx.rank() as usize, ctx.size() as usize, mask)
    }

    fn from_rank(
        grid: &Grid,
        rank: usize,
        size: usize,
        mask: &BoundaryMask,
    ) -> ProjectResult<Self> {
        let (start, width) = split_grid(rank, size, grid);
        let columns = owned_node_columns(start, width);
        Ok(Self {
            local_indices: free_local_indices(grid, &columns, mask)?,
            owned_len: columns.len() * grid.column_dofs(),
        })
    }

    /// Длина куска полосы, в который раскладывается короткий вектор.
    pub fn owned_len(&self) -> usize {
        self.owned_len
    }

    /// Число свободных неизвестных на этом ранге.
    pub fn len(&self) -> usize {
        self.local_indices.len()
    }

    pub fn is_empty(&self) -> bool {
        self.local_indices.is_empty()
    }

    /// Разложить короткий свободный вектор в кусок полосы (закреплённые — нули).
    pub fn expand_into(&self, short: &[f64], owned: &mut [f64]) -> ProjectResult<()> {
        if short.len() != self.local_indices.len() {
            return Err(ProjectError::DimensionMismatch(format!(
                "owned free expand: short length {}, expected {}",
                short.len(),
                self.local_indices.len()
            )));
        }
        owned.fill(0.0);
        for (&local, &value) in self.local_indices.iter().zip(short) {
            let slot = owned.get_mut(local).ok_or_else(|| {
                ProjectError::OutOfBounds(format!("owned free local index {local} is out of range"))
            })?;
            *slot = value;
        }
        Ok(())
    }

    /// Взять свободные компоненты из куска полосы.
    pub fn restrict_into(&self, owned: &[f64], short: &mut [f64]) -> ProjectResult<()> {
        if short.len() != self.local_indices.len() {
            return Err(ProjectError::DimensionMismatch(format!(
                "owned free restrict: short length {}, expected {}",
                short.len(),
                self.local_indices.len()
            )));
        }
        for (slot, &local) in short.iter_mut().zip(self.local_indices.iter()) {
            let value = owned.get(local).ok_or_else(|| {
                ProjectError::OutOfBounds(format!("owned free local index {local} is out of range"))
            })?;
            *slot = *value;
        }
        Ok(())
    }
}

/// Локальные индексы свободных степеней свободы в упаковке куска полосы.
fn free_local_indices(
    grid: &Grid,
    columns: &Range<usize>,
    mask: &BoundaryMask,
) -> ProjectResult<Vec<usize>> {
    let n_columns = columns.len();
    let mut local_indices = Vec::new();
    for j in 0..grid.y_lines().len() {
        for (local_i, i) in columns.clone().enumerate() {
            let dofs = grid.node_dofs(i, j)?;
            for (component, &global) in dofs.iter().enumerate() {
                if mask.is_free(global) {
                    local_indices.push(4 * (local_i + n_columns * j) + component);
                }
            }
        }
    }
    Ok(local_indices)
}

#[cfg(test)]
mod tests {
    use super::OwnedFree;
    use crate::ElementalFormsOfLoadAndSupport::bc::hinge_mask;
    use crate::data::Data;
    use crate::grid::Grid;

    use super::super::distributed::split_grid;
    use super::super::distributed_operator::owned_node_columns;

    fn global_at(grid: &Grid, columns: &std::ops::Range<usize>, local: usize) -> usize {
        let n_columns = columns.len();
        let packed = local / 4;
        let component = local % 4;
        let local_i = packed % n_columns;
        let j = packed / n_columns;
        grid.node_dofs(columns.start + local_i, j).unwrap()[component]
    }

    #[test]
    fn ranks_partition_free_dofs_and_roundtrip() {
        let data = Data::stage_one().unwrap();
        let grid = data.grid();
        let mask = hinge_mask(grid);
        for size in [1usize, 2, 3, 4, 8] {
            let mut hits = vec![0usize; grid.n_dofs()];
            let mut count = 0usize;
            for rank in 0..size {
                let free = OwnedFree::from_rank(grid, rank, size, &mask).unwrap();
                let (start, width) = split_grid(rank, size, grid);
                let columns = owned_node_columns(start, width);
                let owned_len = columns.len() * grid.column_dofs();
                assert_eq!(free.owned_len(), owned_len);
                let short: Vec<f64> = (0..free.len()).map(|k| (k + 1) as f64).collect();
                let mut owned = vec![7.0; owned_len];
                free.expand_into(&short, &mut owned).unwrap();

                let mut recovered = Vec::new();
                for &local in &free.local_indices {
                    let global = global_at(grid, &columns, local);
                    recovered.push(global);
                    hits[global] += 1;
                    assert_eq!(owned[local], short[recovered.len() - 1]);
                }
                for j in 0..grid.y_lines().len() {
                    for (local_i, i) in columns.clone().enumerate() {
                        let dofs = grid.node_dofs(i, j).unwrap();
                        for (component, &global) in dofs.iter().enumerate() {
                            if mask.is_free(global) {
                                continue;
                            }
                            let local = 4 * (local_i + columns.len() * j) + component;
                            assert_eq!(owned[local], 0.0, "закреплённый номер {global}");
                        }
                    }
                }
                let mut back = vec![0.0; free.len()];
                free.restrict_into(&owned, &mut back).unwrap();
                assert_eq!(back, short);
                assert_eq!(free.is_empty(), short.is_empty());
                count += free.len();
                let mut expected = Vec::new();
                for j in 0..grid.y_lines().len() {
                    for i in columns.clone() {
                        for &global in &grid.node_dofs(i, j).unwrap() {
                            if mask.is_free(global) {
                                expected.push(global);
                            }
                        }
                    }
                }
                assert_eq!(recovered, expected);
            }
            assert_eq!(count, mask.free.len());
            for (global, &hit) in hits.iter().enumerate() {
                assert_eq!(hit, usize::from(mask.is_free(global)), "dof {global}");
            }
        }
    }

    #[test]
    fn wrong_lengths_are_rejected() {
        let data = Data::stage_one().unwrap();
        let grid = data.grid();
        let mask = hinge_mask(grid);
        let free = OwnedFree::from_rank(grid, 0, 1, &mask).unwrap();
        let mut owned = vec![0.0; grid.n_dofs()];
        assert!(free.expand_into(&[], &mut owned).is_err());
        assert!(free.restrict_into(&owned, &mut []).is_err());
        let broken = OwnedFree {
            local_indices: vec![grid.n_dofs()],
            owned_len: grid.n_dofs(),
        };
        assert!(broken.expand_into(&[1.0], &mut owned).is_err());
        assert!(broken.restrict_into(&owned, &mut [0.0]).is_err());
    }
}
