//! Разрез пластины по рангам для умножения на `K` и на `C_b`.
//!
//! Списки строятся один раз до шагов по времени. Значения прогиба в них не хранятся:
//! одни и те же номера служат и жёсткости, и вязкости.

use crate::errors::{ProjectError, ProjectResult};
use crate::grid::Grid;

/// Полоса одного ранга: свои прямоугольники, свои неизвестные и обмен с соседями.
/// Локальный вектор короче: сначала номера из `owned`, затем номера из `halo`.
pub struct Distribution {
    /// Столбцы прямоугольников этого ранга, полуинтервал по индексу `i`.
    /// Пустой диапазон значит, что рангу не досталось столбцов.
    pub elements: std::ops::Range<usize>,
    /// Глобальные номера своих неизвестных, по возрастанию.
    /// Столбец узлов на стыке двух рангов принадлежит левому, меньшему рангу.
    pub owned: Vec<usize>,
    /// Глобальные номера чужих неизвестных, без которых свои прямоугольники
    /// не посчитать, по возрастанию.
    pub halo: Vec<usize>,
    /// Ореол и ранг, который его присылает. Совпадает с `halo`.
    /// `None`, если левого соседа нет.
    pub from_left: Option<NeighborDofs>,
    /// Свой правый столбец узлов и ранг, который его просит.
    /// Номера входят в `owned`. `None`, если правого соседа нет.
    pub to_right: Option<NeighborDofs>,
}

/// Список неизвестных для одного соседа.
pub struct NeighborDofs {
    /// Ранг соседа.
    pub rank: i32,
    /// Глобальные номера в порядке передачи, по возрастанию.
    pub global: Vec<usize>,
}

impl Distribution {
    /// distribution(grid, rank, nprocs) -> Result<Distribution, ProjectError>
    ///
    /// Разрез сетки для одного ранга. MPI не вызывается.
    ///
    /// # Arguments
    /// - `grid`: тензорная сетка прямоугольников.
    /// - `rank`: номер процесса, `0 <= rank < nprocs`. Его даёт `Context::rank`.
    /// - `nprocs`: число процессов. Его даёт `Context::size`.
    ///
    /// # Description
    /// Режутся столбцы прямоугольников, индекс `i`. Число непустых полос
    /// `P = min(nprocs, grid.n_x())`. Столбцы делятся почти поровну, лишние
    /// достаются младшим рангам. Ранг не меньше `P` получает пустой разрез.
    ///
    /// Прямоугольник `(i, j)` принадлежит владельцу столбца `i` при любом `j`.
    /// Столбец узлов `c = 0` принадлежит владельцу прямоугольников `i = 0`.
    /// Последний столбец узлов принадлежит владельцу последнего столбца
    /// прямоугольников. Промежуточный столбец `c` стоит между прямоугольниками
    /// `i = c - 1` и `i = c`; если владельцы разные, столбец забирает меньший ранг.
    ///
    /// В `owned` попадают все четыре неизвестных каждого своего узла, по всем
    /// строкам `j`, по возрастанию глобального номера. В `halo` попадает левый
    /// стыковой столбец, если им владеет другой ранг. `from_left` повторяет этот
    /// столбец и номер левого ранга. `to_right` — свой правый стыковой столбец
    /// и номер правого ранга, если такой ранг есть.
    ///
    /// На сетке первого опыта при двух процессах ранг 0 получает столбцы
    /// прямоугольников `0..2`, 60 своих номеров и пустой ореол. Ранг 1 получает
    /// столбцы `2..4`, 40 своих номеров и 20 номеров ореола, столбец узлов `2`.
    ///
    /// # Returns
    /// - `Distribution`: списки этого ранга. Ошибка возвращается, если номер
    ///   ранга или число процессов недопустимы.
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

        let dofs_of_node_columns = |node_columns: std::ops::RangeInclusive<usize>| {
            let mut global_dofs = Vec::new();
            for row in 0..=grid.n_y() {
                for node_column in node_columns.clone() {
                    global_dofs.extend(grid.node_dofs(node_column, row)?);
                }
            }
            Ok::<_, ProjectError>(global_dofs)
        };

        let first_owned = start + usize::from(rank_index > 0);
        let owned = dofs_of_node_columns(first_owned..=end)?;

        let halo = if rank_index > 0 {
            dofs_of_node_columns(start..=start)?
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
                global: dofs_of_node_columns(end..=end)?,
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
    /// Место каждого глобального номера в локальном векторе этого ранга.
    ///
    /// # Arguments
    /// - `n_dofs`: длина полной системы, `grid.n_dofs()` той же сетки, по которой собран разрез.
    ///
    /// # Description
    /// Локальный вектор короче полной системы. Сначала в нём лежат свои неизвестные
    /// в порядке `owned`, сразу за ними — ореол в порядке `halo`. Функция строит
    /// таблицу длины `n_dofs`: по глобальному номеру она даёт место в этом векторе.
    /// Номер из `owned` на позиции `k` получает место `k`. Номер из `halo` на
    /// позиции `k` получает место `owned.len() + k`. Остальные места пустые:
    /// этого неизвестного на ранге нет.
    ///
    /// Таблица нужна, чтобы 16 глобальных номеров прямоугольника из `element_dofs`
    /// положить в локальный вектор. Скалярное произведение по-прежнему берётся
    /// только по первым `owned.len()` местам. Ореол в него не входит.
    ///
    /// # Returns
    /// - `Vec<Option<usize>>`: таблица длины `n_dofs`. Ошибка возвращается, если
    ///   номер не меньше `n_dofs`, повторяется внутри списка или одновременно
    ///   лежит в `owned` и в `halo`.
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
