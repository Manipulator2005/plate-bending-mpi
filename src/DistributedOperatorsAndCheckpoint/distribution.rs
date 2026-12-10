//! Полосы столбцов элементов и обмен на левом стыке через `PersistentPair`.

use crate::errors::ProjectResult;
use crate::grid::Grid;
use crate::mpi::{Context, PersistentPair};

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

/// Число `f64` в одном узловом столбце: 4 компоненты × линии `y`.
pub fn column_dofs(grid: &Grid) -> usize {
    4 * grid.y_lines().len()
}

/// Подготовить пару send/recv с левым соседом для стыкового столбца `u`.
///
/// У ранга 0 левого соседа нет. На каждом применении оператора вызывают
/// [`receive_left_column`]: он копирует `send_to_left` в буфер, делает
/// `Start`/`Wait` и пишет принятый столбец в `left_column`.
pub fn prepare_receive_left_column<'a>(
    ctx: &'a Context,
    grid: &Grid,
) -> Option<PersistentPair<'a>> {
    let rank = ctx.rank();
    if rank == 0 {
        return None;
    }
    Some(PersistentPair::new(
        ctx,
        rank - 1,
        TAG_U_COLUMN,
        column_dofs(grid),
    ))
}

/// Подготовить пару с правым соседом: отправка ему правого стыкового столбца.
///
/// Парная сторона к [`prepare_receive_left_column`]: тот же тег и длина.
pub fn prepare_send_right_column<'a>(ctx: &'a Context, grid: &Grid) -> Option<PersistentPair<'a>> {
    let rank = ctx.rank();
    let size = ctx.size();
    if rank + 1 >= size {
        return None;
    }
    let (start, width) = split_grid(rank as usize, size as usize, grid);
    if width == 0 {
        return None;
    }
    let col_end = start + width;
    if col_end >= grid.n_x() {
        return None;
    }
    Some(PersistentPair::new(
        ctx,
        rank + 1,
        TAG_U_COLUMN,
        column_dofs(grid),
    ))
}

/// Обмен с левым соседом по заранее подготовленной паре.
///
/// Как `PersistentPair::exchange` в лекции: до возврата приём завершён.
/// `send_to_left` — что уходит налево (для фазы `u` часто нули); `left_column`
/// — принятый стыковой столбец ореола.
pub fn receive_left_column(
    pair: &mut PersistentPair<'_>,
    send_to_left: &[f64],
    left_column: &mut [f64],
) {
    pair.exchange(send_to_left, left_column);
}

/// Обмен с правым соседом: отдать ему правый стыковой столбец.
///
/// Парная сторона к [`receive_left_column`]. В фазе `u` `send_to_right` —
/// свой правый узловой столбец, `from_right` — служебный буфер той же длины.
pub fn send_right_column(
    pair: &mut PersistentPair<'_>,
    send_to_right: &[f64],
    from_right: &mut [f64],
) {
    pair.exchange(send_to_right, from_right);
}

/// Выполнить оператор для текущего ранга MPI.
///
/// Перед элементным циклом — обмен A стыкового столбца `u`:
/// 1. с левым соседом ([`prepare_receive_left_column`] / [`receive_left_column`]);
/// 2. с правым ([`prepare_send_right_column`] / [`send_right_column`]).
///
/// Один и тот же порядок на всех рангах: иначе взаимная блокировка.
/// В фазе `u` налево обычно шлют нули и принимают ореол; направо отдают
/// свой правый столбец `u` и принимают служебный буфер.
pub fn mpi_operator(
    operator: &dyn Fn(&Grid, usize, usize, &mut [f64]) -> ProjectResult<Vec<f64>>,
    grid: &Grid,
    ctx: &Context,
    left_u: Option<&mut PersistentPair<'_>>,
    right_u: Option<&mut PersistentPair<'_>>,
    send_to_left: &[f64],
    left_column: &mut [f64],
    send_to_right: &[f64],
    from_right: &mut [f64],
) -> ProjectResult<Vec<f64>> {
    let rank = ctx.rank() as usize;
    let size = ctx.size() as usize;

    let (local_start, local_width) = split_grid(rank, size, grid);

    // Обмен A: сначала левый стык, затем правый — одинаково на каждом ранге.
    if let Some(pair) = left_u {
        receive_left_column(pair, send_to_left, left_column);
    }
    if let Some(pair) = right_u {
        send_right_column(pair, send_to_right, from_right);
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
