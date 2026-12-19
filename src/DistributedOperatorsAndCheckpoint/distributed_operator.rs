//! Действие локального оператора на полосе ранга.

use std::ops::Range;

use crate::errors::{ProjectError, ProjectResult};
use crate::grid::Grid;
use crate::mpi::{Context, PersistentRecv, PersistentSend};

use super::agree_result;
use super::distributed::{
    add_owned_column, copy_owned_column, needs_left_column, needs_right_column,
    prepare_receive_left_column, prepare_recv_right_force, prepare_send_left_force,
    prepare_send_right_column, split_grid,
};
use super::owned_free::OwnedFree;

/// Четыре постоянных обмена стыка одной полосы и их буферы.
///
/// Создаётся один раз на расчёт: умножения на операторе память не выделяют.
pub struct StripExchange<'a> {
    from_left: Option<PersistentRecv<'a>>,
    to_right: Option<PersistentSend<'a>>,
    force_to_left: Option<PersistentSend<'a>>,
    force_from_right: Option<PersistentRecv<'a>>,
    /// Буферы стыка: левый столбец `u`, правый столбец и силы для левого соседа.
    columns: ColumnBuffers,
    /// Два куска полосы для умножения на коротких векторах.
    owned_u: Vec<f64>,
    owned_v: Vec<f64>,
}

/// Буферы стыковых столбцов. Пустые, если с этой стороны соседа нет.
struct ColumnBuffers {
    left_u: Vec<f64>,
    right: Vec<f64>,
    force_left: Vec<f64>,
}

impl ColumnBuffers {
    fn new(ctx: &Context, grid: &Grid) -> Self {
        let (rank, size) = (ctx.rank() as usize, ctx.size() as usize);
        let side = |needed: bool| vec![0.0; if needed { grid.column_dofs() } else { 0 }];
        Self {
            left_u: side(needs_left_column(rank, size, grid)),
            right: side(needs_right_column(rank, size, grid)),
            force_left: side(needs_left_column(rank, size, grid)),
        }
    }
}

impl<'a> StripExchange<'a> {
    pub fn new(ctx: &'a Context, grid: &Grid) -> Self {
        let (start, width) = split_grid(ctx.rank() as usize, ctx.size() as usize, grid);
        let owned_len = owned_node_columns(start, width).len() * grid.column_dofs();
        Self {
            from_left: prepare_receive_left_column(ctx, grid),
            to_right: prepare_send_right_column(ctx, grid),
            force_to_left: prepare_send_left_force(ctx, grid),
            force_from_right: prepare_recv_right_force(ctx, grid),
            columns: ColumnBuffers::new(ctx, grid),
            owned_u: vec![0.0; owned_len],
            owned_v: vec![0.0; owned_len],
        }
    }

    /// Умножить оператор на кусок полосы `u` и записать результат в `v`.
    pub fn apply(
        &mut self,
        operator: &dyn Fn(&Grid, usize, usize, &[f64; 16]) -> ProjectResult<[f64; 16]>,
        grid: &Grid,
        ctx: &Context,
        u: &[f64],
        v: &mut [f64],
    ) -> ProjectResult<()> {
        exchange_and_apply(
            operator,
            grid,
            ctx,
            self.from_left.as_mut(),
            self.to_right.as_mut(),
            self.force_to_left.as_mut(),
            self.force_from_right.as_mut(),
            &mut self.columns,
            u,
            v,
        )
    }

    /// Умножить оператор на короткий вектор свободных неизвестных ранга.
    ///
    /// Закреплённые номера при раскладке обнуляются. Результат собирается
    /// обратно в короткий вектор той же длины.
    pub fn apply_free(
        &mut self,
        operator: &dyn Fn(&Grid, usize, usize, &[f64; 16]) -> ProjectResult<[f64; 16]>,
        grid: &Grid,
        ctx: &Context,
        free: &OwnedFree,
        x_short: &[f64],
        y_short: &mut [f64],
    ) -> ProjectResult<()> {
        agree_result(ctx, free.expand_into(x_short, &mut self.owned_u))?;
        exchange_and_apply(
            operator,
            grid,
            ctx,
            self.from_left.as_mut(),
            self.to_right.as_mut(),
            self.force_to_left.as_mut(),
            self.force_from_right.as_mut(),
            &mut self.columns,
            &self.owned_u,
            &mut self.owned_v,
        )?;
        agree_result(ctx, free.restrict_into(&self.owned_v, y_short))
    }
}

/// Индекс глобального номера в куске полосы этого ранга. `None` для чужого узла.
pub fn owned_local_dof(grid: &Grid, ctx: &Context, global: usize) -> Option<usize> {
    let (start, width) = split_grid(ctx.rank() as usize, ctx.size() as usize, grid);
    local_dof(grid, &owned_node_columns(start, width), global)
}

/// Узловые столбцы ранга. Стык `start` принадлежит левому рангу.
pub(super) fn owned_node_columns(start: usize, width: usize) -> Range<usize> {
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
    // `then`, а не `then_some`: для чужого столбца слева `i - columns.start`
    columns
        .contains(&i)
        .then(|| 4 * ((i - columns.start) + columns.len() * j) + component)
}

/// Записать в `v` действие `operator` на куске поля `u` этого ранга.
///
/// `left_column` уже принят. Силы чужого левого столбца пишутся в `force_left`.
fn mpi_operator(
    operator: &dyn Fn(&Grid, usize, usize, &[f64; 16]) -> ProjectResult<[f64; 16]>,
    grid: &Grid,
    ctx: &Context,
    u: &[f64],
    left_column: &[f64],
    v: &mut [f64],
    force_left: &mut [f64],
) -> ProjectResult<()> {
    let (start, width) = split_grid(ctx.rank() as usize, ctx.size() as usize, grid);
    // range столбцов для текущего ранга
    let columns = owned_node_columns(start, width);
    // если ранг не нулевой, то есть левый сосед, и у него есть столбец, который нам нужен
    let interface = (width > 0 && start > 0).then_some(start..start + 1);
    // обнулим v и force_left, чтобы аккумулировать силы
    v.fill(0.0);
    force_left.fill(0.0);
    for i in start..start + width {
        for j in 0..grid.n_y() {
            let dofs = grid.element_dofs(i, j)?;
            let local_u = element_values(grid, &columns, interface.as_ref(), u, left_column, dofs)?;
            let local_f = operator(grid, i, j, &local_u)?;
            for (global, force) in dofs.into_iter().zip(local_f) {
                if let Some(index) = local_dof(grid, &columns, global) {
                    v[index] += force;
                } else if let Some(ref interface) = interface {
                    let index = local_dof(grid, interface, global).ok_or_else(|| {
                        ProjectError::OutOfBounds(format!(
                            "dof {global} is outside the owned strip and the left column"
                        ))
                    })?;
                    force_left[index] += force;
                }
            }
        }
    }
    Ok(())
}

/// Полный matvec на полосе: обмен `u`, действие оператора, возврат сил на стык.
///
/// Длины проверяются до первого сообщения: иначе сосед остался бы ждать.
pub fn apply_mpi_operator(
    operator: &dyn Fn(&Grid, usize, usize, &[f64; 16]) -> ProjectResult<[f64; 16]>,
    grid: &Grid,
    ctx: &Context,
    from_left: Option<&mut PersistentRecv<'_>>,
    to_right: Option<&mut PersistentSend<'_>>,
    force_to_left: Option<&mut PersistentSend<'_>>,
    force_from_right: Option<&mut PersistentRecv<'_>>,
    u: &[f64],
    v: &mut [f64],
) -> ProjectResult<()> {
    exchange_and_apply(
        operator,
        grid,
        ctx,
        from_left,
        to_right,
        force_to_left,
        force_from_right,
        &mut ColumnBuffers::new(ctx, grid),
        u,
        v,
    )
}

/// Тело [`apply_mpi_operator`] на готовых буферах стыка.
#[allow(clippy::too_many_arguments)]
fn exchange_and_apply(
    operator: &dyn Fn(&Grid, usize, usize, &[f64; 16]) -> ProjectResult<[f64; 16]>,
    grid: &Grid,
    ctx: &Context,
    from_left: Option<&mut PersistentRecv<'_>>,
    to_right: Option<&mut PersistentSend<'_>>,
    force_to_left: Option<&mut PersistentSend<'_>>,
    force_from_right: Option<&mut PersistentRecv<'_>>,
    buffers: &mut ColumnBuffers,
    u: &[f64],
    v: &mut [f64],
) -> ProjectResult<()> {
    let rank = ctx.rank() as usize;
    let size = ctx.size() as usize;
    let (start, width) = split_grid(rank, size, grid);
    let columns = owned_node_columns(start, width);
    let need_left = needs_left_column(rank, size, grid);
    let need_right = needs_right_column(rank, size, grid);
    let lines = grid.y_lines().len();
    let interface = (width > 0 && start > 0).then_some(start..start + 1);
    let ColumnBuffers {
        left_u,
        right,
        force_left,
    } = buffers;
    let ready = if need_left != from_left.is_some()
        || need_right != to_right.is_some()
        || need_left != force_to_left.is_some()
        || need_right != force_from_right.is_some()
    {
        Err(ProjectError::InvalidArgs(
            "mpi operator exchange does not match the strip".into(),
        ))
    } else if need_right && right.len() != grid.column_dofs() {
        Err(ProjectError::DimensionMismatch(
            "invalid right column length".into(),
        ))
    } else {
        check_lengths(grid, &columns, interface.as_ref(), u, left_u, v, force_left)
    };
    // До первого recv все ранги должны подтвердить готовность к обмену.
    agree_result(ctx, ready)?;

    if let Some(recv) = from_left {
        recv.recv(left_u);
    }
    if let Some(send) = to_right {
        copy_owned_column(u, columns.len(), lines, columns.len() - 1, right);
        send.send(right);
    }

    // При локальной ошибке никто не должен ждать возврата сил.
    agree_result(
        ctx,
        mpi_operator(operator, grid, ctx, u, left_u, v, force_left),
    )?;

    // Сначала отдача сил налево, потом приём справа.
    if let Some(send) = force_to_left {
        send.send(force_left);
    }
    if let Some(recv) = force_from_right {
        recv.recv(right);
        add_owned_column(v, columns.len(), lines, columns.len() - 1, right);
    }
    Ok(())
}

fn check_lengths(
    grid: &Grid,
    columns: &Range<usize>,
    interface: Option<&Range<usize>>,
    u: &[f64],
    left_column: &[f64],
    v: &[f64],
    force_left: &[f64],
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
    if let Some(interface) = interface {
        let column_dofs = interface.len() * grid.column_dofs();
        if left_column.len() != column_dofs {
            return Err(ProjectError::DimensionMismatch(format!(
                "mpi operator expects left_column of length {column_dofs}, got {}",
                left_column.len()
            )));
        }
        if force_left.len() != column_dofs {
            return Err(ProjectError::DimensionMismatch(format!(
                "mpi operator expects force_left of length {column_dofs}, got {}",
                force_left.len()
            )));
        }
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
