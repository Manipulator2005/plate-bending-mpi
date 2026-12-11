//! Полосы столбцов элементов и односторонний обмен стыкового столбца `u`.

use crate::errors::ProjectResult;
use crate::grid::Grid;
use crate::mpi::{Context, PersistentRecv, PersistentSend};

/// Тег обмена значений `u` на вертикальном стыке полос.
pub const TAG_U_COLUMN: i32 = 1;

const LOCAL_SYSTEM_SIZE: usize = 16;

/// Разделить столбцы элементов между рангами.
///
/// Первые `n_x % size` рангов получают на один столбец больше.
/// Возвращает `(start, width)`: полуинтервал столбцов `[start, start + width)`.
fn split_grid(rank: usize, size: usize, grid: &Grid) -> (usize, usize) {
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
fn needs_left_column(rank: usize, size: usize, grid: &Grid) -> bool {
    let (start, width) = split_grid(rank, size, grid);
    width > 0 && start > 0
}

/// Есть сосед справа, которому нужен наш правый столбец.
fn needs_right_column(rank: usize, size: usize, grid: &Grid) -> bool {
    let (start, width) = split_grid(rank, size, grid);
    width > 0 && start + width < grid.n_x()
}

/// Подготовить приём левого стыкового столбца `u` от ранга `rank - 1`.
///
/// Только `MPI_Recv_init`: ранг ничего не отправляет налево. У ранга без
/// левого стыка — `None` (ранг 0 и пустые хвосты).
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
///
/// Только `MPI_Send_init`. Парная сторона к [`prepare_receive_left_column`]:
/// тот же тег и длина. У последнего ранга с элементами — `None`.
pub fn prepare_send_right_column<'a>(
    ctx: &'a Context,
    grid: &Grid,
) -> Option<PersistentSend<'a>> {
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

/// Принять левый стыковой столбец. До возврата `Wait` завершён.
pub fn receive_left_column(recv: &mut PersistentRecv<'_>, left_column: &mut [f64]) {
    recv.recv(left_column);
}

/// Отправить правый стыковой столбец соседу справа. До возврата `Wait` завершён.
pub fn send_right_column(send: &mut PersistentSend<'_>, right_column: &[f64]) {
    send.send(right_column);
}

/// Выполнить оператор для текущего ранга MPI.
///
/// `from_left` и `to_right` готовят один раз снаружи
/// ([`prepare_receive_left_column`], [`prepare_send_right_column`]) и передают
/// на каждый вызов. Перед элементным циклом — обмен A: сначала `Wait` приёма
/// слева, потом `Wait` отправки направо. `left_column` пишется только если
/// есть `from_left`, `right_column` читается только если есть `to_right`.
pub fn mpi_operator(
    operator: &dyn Fn(&Grid, usize, usize, &mut [f64]) -> ProjectResult<Vec<f64>>,
    grid: &Grid,
    ctx: &Context,
    from_left: Option<&mut PersistentRecv<'_>>,
    to_right: Option<&mut PersistentSend<'_>>,
    left_column: &mut [f64],
    right_column: &[f64],
) -> ProjectResult<Vec<f64>> {
    let rank = ctx.rank() as usize;
    let size = ctx.size() as usize;

    let (local_start, local_width) = split_grid(rank, size, grid);

    if let Some(recv) = from_left {
        receive_left_column(recv, left_column);
    }
    if let Some(send) = to_right {
        send_right_column(send, right_column);
    }

    let mut local_res = vec![0.0; LOCAL_SYSTEM_SIZE];
    for i in local_start..local_start + local_width {
        for j in 0..grid.n_y() {
            operator(grid, i, j, &mut local_res)?;
        }
    }

    let _ = (ctx, local_start, local_width);
    Ok(local_res)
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
