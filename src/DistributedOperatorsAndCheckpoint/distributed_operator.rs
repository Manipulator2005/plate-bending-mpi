//! Действие локального оператора на полосе ранга.

use std::ops::Range;

use crate::errors::{ProjectError, ProjectResult};
use crate::grid::Grid;
use crate::mpi::Context;

use super::distributed::split_grid;

/// Узловые столбцы ранга. Стык `start` принадлежит левому рангу.
fn owned_node_columns(start: usize, width: usize) -> Range<usize> {
    match (start, width) {
        (_, 0) => start..start,
        (0, width) => 0..width + 1,
        (start, width) => start + 1..start + 1 + width,
    }
}

/// Индекс в куске `u`/`v`, если узловой столбец входит в `columns`.
/// Перевод глобального индекса в локальный.
fn local_dof(grid: &Grid, columns: &Range<usize>, global: usize) -> Option<usize> {
    let nodes_x = grid.x_lines().len();
    let (node, component) = (global / 4, global % 4);
    let (i, j) = (node % nodes_x, node / nodes_x);
    columns
        .contains(&i)
        .then_some(4 * ((i - columns.start) + columns.len() * j) + component)
}

/// Записать в `v` действие `operator` на куске поля `u` этого ранга.
///
/// `u` и `v` — только узлы ранга, одна и та же нарезка. `left_column` уже
/// принят снаружи: это чужой левый столбец (от ранга `rank - 1`), его элементы полосы читают, но
/// в `u` его нет. Обмена между рангами внутри нет. Силы чужого столбца в `v` не пишутся (только свои).
pub fn mpi_operator(
    operator: &dyn Fn(&Grid, usize, usize, &[f64; 16]) -> ProjectResult<[f64; 16]>,
    grid: &Grid,
    ctx: &Context,
    u: &[f64],
    left_column: &[f64],
    v: &mut [f64],
) -> ProjectResult<()> {
    let (start, width) = split_grid(ctx.rank() as usize, ctx.size() as usize, grid);
    // range столбцов для текущего ранга
    let columns = owned_node_columns(start, width);
    // если ранг не нулевой, то есть левый сосед, и у него есть столбец, который нам нужен
    let interface = (width > 0 && start > 0).then_some(start..start + 1);
    // проверка размеров векторов
    check_lengths(grid, &columns, interface.is_some(), u, left_column, v)?;

    // обнулим v
    v.fill(0.0);
    for i in start..start + width {
        for j in 0..grid.n_y() {
            let dofs = grid.element_dofs(i, j)?;
            let local_u = element_values(grid, &columns, interface.as_ref(), u, left_column, dofs)?;
            let local_f = operator(grid, i, j, &local_u)?;
            for (global, force) in dofs.into_iter().zip(local_f) {
                if let Some(index) = local_dof(grid, &columns, global) {
                    v[index] += force;
                }
            }
        }
    }
    Ok(())
}

fn check_lengths(
    grid: &Grid,
    columns: &Range<usize>,
    has_interface: bool,
    u: &[f64],
    left_column: &[f64],
    v: &[f64],
) -> ProjectResult<()> {
    // сколько узлов в текущем ранге
    let expected = columns.len() * grid.column_dofs();
    // чек на размерность векторов
    if u.len() != expected || v.len() != expected {
        return Err(ProjectError::DimensionMismatch(format!(
            "mpi operator expects u and v of length {expected}, got {} and {}",
            u.len(),
            v.len()
        )));
    }
    // проверка на размерность левого столбца
    if has_interface && left_column.len() != grid.column_dofs() {
        return Err(ProjectError::DimensionMismatch(format!(
            "mpi operator expects left_column of length {}, got {}",
            grid.column_dofs(),
            left_column.len()
        )));
    }
    Ok(())
}

/// Шестнадцать перемещений элемента: свой столбец из `u`, левый стык из `left_column`.
fn element_values(
    grid: &Grid,
    columns: &Range<usize>,
    interface: Option<&Range<usize>>,
    u: &[f64],
    left_column: &[f64],
    dofs: [usize; 16],
) -> ProjectResult<[f64; 16]> {
    let mut values = [0.0; 16];
    for (slot, global) in values.iter_mut().zip(dofs) {
        *slot = displacement(grid, columns, interface, u, left_column, global)?;
    }
    Ok(values)
}

/// Значение одной степени свободы: из своего куска или из левого столбца.
fn displacement(
    grid: &Grid,
    columns: &Range<usize>,
    interface: Option<&Range<usize>>,
    u: &[f64],
    left_column: &[f64],
    global: usize,
) -> ProjectResult<f64> {
    if let Some(index) = local_dof(grid, columns, global) {
        return Ok(u[index]);
    }
    let column = interface.ok_or_else(|| {
        ProjectError::OutOfBounds(format!("dof {global} is outside the owned strip"))
    })?;
    let index = local_dof(grid, column, global).ok_or_else(|| {
        ProjectError::OutOfBounds(format!("dof {global} is outside the left column"))
    })?;
    Ok(left_column[index])
}

#[cfg(test)]
mod tests {
    use super::owned_node_columns;
    use crate::grid::Grid;

    use crate::DistributedOperatorsAndCheckpoint::distributed::split_grid;

    fn grid_with_columns(n_x: usize) -> Grid {
        let x: Vec<f64> = (0..=n_x).map(|i| i as f64).collect();
        Grid::new(&x, &[0.0, 1.0]).unwrap()
    }

    #[test]
    fn owned_columns_cover_every_node_column_once() {
        let grid = grid_with_columns(10);
        let size = 4;
        let mut covered = vec![0; grid.x_lines().len()];
        for rank in 0..size {
            let (start, width) = split_grid(rank, size, &grid);
            for i in owned_node_columns(start, width) {
                covered[i] += 1;
            }
        }
        assert!(covered.iter().all(|hits| *hits == 1));
    }
}
