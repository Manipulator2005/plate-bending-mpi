//! Полосы столбцов элементов и односторонний обмен стыковых столбцов.

use crate::grid::Grid;
use crate::mpi::{Context, PersistentRecv, PersistentSend};

/// Тег обмена значений `u` на вертикальном стыке полос.
const TAG_U_COLUMN: i32 = 1;
/// Тег обмена частичных сил (или вкладов диагонали) на том же стыке.
const TAG_F_COLUMN: i32 = 2;

/// Разделить столбцы элементов между рангами.
///
/// Первые `n_x % size` рангов получают на один столбец больше.
/// Возвращает `(start, width)`: полуинтервал столбцов `[start, start + width)`.
pub(super) fn split_grid(rank: usize, size: usize, grid: &Grid) -> (usize, usize) {
    debug_assert!(size > 0);
    let n_x = grid.n_x();
    let base = n_x / size;
    let remainder = n_x % size;
    let start = if rank < remainder {
        rank * (base + 1)
    } else {
        remainder * (base + 1) + (rank - remainder) * base
    };
    let width = if rank < remainder { base + 1 } else { base };
    (start, width)
}

/// Есть чужой столбец слева: своя полоса не пуста и не начинается с нуля.
pub(super) fn needs_left_column(rank: usize, size: usize, grid: &Grid) -> bool {
    let (start, width) = split_grid(rank, size, grid);
    width > 0 && start > 0
}

/// Есть сосед справа, которому нужен наш правый столбец.
pub(super) fn needs_right_column(rank: usize, size: usize, grid: &Grid) -> bool {
    let (start, width) = split_grid(rank, size, grid);
    width > 0 && start + width < grid.n_x()
}

/// Подготовить приём левого стыкового столбца `u` от ранга `rank - 1`.
pub fn prepare_receive_left_column<'a>(
    ctx: &'a Context,
    grid: &Grid,
) -> Option<PersistentRecv<'a>> {
    let rank = ctx.rank() as usize;
    let size = ctx.size() as usize;
    if !needs_left_column(rank, size, grid) {
        return None;
    }
    Some(PersistentRecv::new(
        ctx,
        ctx.rank() - 1,
        TAG_U_COLUMN,
        grid.column_dofs(),
    ))
}

/// Подготовить отправку правого стыкового столбца рангу `rank + 1`.
pub fn prepare_send_right_column<'a>(ctx: &'a Context, grid: &Grid) -> Option<PersistentSend<'a>> {
    let rank = ctx.rank() as usize;
    let size = ctx.size() as usize;
    if !needs_right_column(rank, size, grid) {
        return None;
    }
    Some(PersistentSend::new(
        ctx,
        ctx.rank() + 1,
        TAG_U_COLUMN,
        grid.column_dofs(),
    ))
}

/// Подготовить отправку частичных сил левому соседу.
pub fn prepare_send_left_force<'a>(ctx: &'a Context, grid: &Grid) -> Option<PersistentSend<'a>> {
    let rank = ctx.rank() as usize;
    let size = ctx.size() as usize;
    if !needs_left_column(rank, size, grid) {
        return None;
    }
    Some(PersistentSend::new(
        ctx,
        ctx.rank() - 1,
        TAG_F_COLUMN,
        grid.column_dofs(),
    ))
}

/// Подготовить приём частичных сил от правого соседа.
pub fn prepare_recv_right_force<'a>(ctx: &'a Context, grid: &Grid) -> Option<PersistentRecv<'a>> {
    let rank = ctx.rank() as usize;
    let size = ctx.size() as usize;
    if !needs_right_column(rank, size, grid) {
        return None;
    }
    Some(PersistentRecv::new(
        ctx,
        ctx.rank() + 1,
        TAG_F_COLUMN,
        grid.column_dofs(),
    ))
}

/// Скопировать локальный узловой столбец из упакованного куска.
pub(super) fn copy_owned_column(
    field: &[f64],
    n_columns: usize,
    lines: usize,
    local_column: usize,
    out: &mut [f64],
) {
    for j in 0..lines {
        for component in 0..4 {
            out[4 * j + component] = field[4 * (local_column + n_columns * j) + component];
        }
    }
}

/// Прибавить столбец к локальному узловому столбцу упакованного куска.
pub(super) fn add_owned_column(
    field: &mut [f64],
    n_columns: usize,
    lines: usize,
    local_column: usize,
    column: &[f64],
) {
    for j in 0..lines {
        for component in 0..4 {
            field[4 * (local_column + n_columns * j) + component] += column[4 * j + component];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::split_grid;
    use crate::grid::Grid;

    fn grid_with_columns(n_x: usize) -> Grid {
        let x: Vec<f64> = (0..=n_x).map(|i| i as f64).collect();
        Grid::new(&x, &[0.0, 1.0]).unwrap()
    }

    #[test]
    fn strips_cover_all_columns_without_gaps() {
        let grid = grid_with_columns(10);
        let size = 4;
        let mut covered = 0;
        let mut next = 0;
        for rank in 0..size {
            let (start, width) = split_grid(rank, size, &grid);
            assert_eq!(start, next);
            next += width;
            covered += width;
        }
        assert_eq!(covered, grid.n_x());
        assert_eq!(next, grid.n_x());
    }

    #[test]
    fn first_ranks_get_the_extra_column() {
        let grid = grid_with_columns(10);
        assert_eq!(split_grid(0, 4, &grid), (0, 3));
        assert_eq!(split_grid(1, 4, &grid), (3, 3));
        assert_eq!(split_grid(2, 4, &grid), (6, 2));
        assert_eq!(split_grid(3, 4, &grid), (8, 2));
    }

    #[test]
    fn more_ranks_than_columns_leave_empty_tails() {
        let grid = grid_with_columns(2);
        assert_eq!(split_grid(0, 4, &grid), (0, 1));
        assert_eq!(split_grid(1, 4, &grid), (1, 1));
        assert_eq!(split_grid(2, 4, &grid), (2, 0));
        assert_eq!(split_grid(3, 4, &grid), (2, 0));
    }
}
