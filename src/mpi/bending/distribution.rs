//! Полоса столбцов одного ранга и номера его неизвестных.

use super::super::Context;
use super::action::agree_result;
use crate::errors::{ProjectError, ProjectResult};
use crate::grid::Grid;
use mpi::collective::SystemOperation;
use mpi::traits::*;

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

    /// relative_difference(ctx, local, reference) -> Result<f64, ProjectError>
    ///
    /// Наибольшая по всем рангам разность своих ячеек `local` и глобального
    /// вектора `reference`, делённая на `max(1, наибольший модуль)`.
    /// Ореол не сравнивается. Коллективный вызов, его делают все ранги.
    /// Сверка прогона `bend-time` с последовательным умножением; решатель её не вызывает.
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
}
