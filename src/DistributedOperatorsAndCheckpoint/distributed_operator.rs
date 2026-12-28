//! Действие локального оператора на полосе ранга.

use std::ops::Range;
use std::sync::Mutex;

use crate::errors::{ProjectError, ProjectResult};
use crate::grid::Grid;
use crate::mpi::{Context, PersistentRecv, PersistentSend};
use crate::parallel::ParallelContext;

use super::agree_result;
use super::distributed::{
    add_owned_column, copy_owned_column, needs_left_column, needs_right_column,
    prepare_receive_left_column, prepare_recv_right_force, prepare_send_left_force,
    prepare_send_right_column, split_grid,
};
use super::local_workspace::LocalWorkspace;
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
    workspace: LocalWorkspace,
    pool: &'a ParallelContext,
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

/// Первое касание: каждый поток обнуляет одинаковый участок обоих полей.
pub(crate) fn prepare_owned(n: usize, pool: &ParallelContext) -> (Vec<f64>, Vec<f64>) {
    if n == 0 {
        return (Vec::new(), Vec::new());
    }
    let mut u = Box::<[f64]>::new_uninit_slice(n);
    let mut v = Box::<[f64]>::new_uninit_slice(n);
    let block = n.div_ceil(pool.nthreads());
    let chunks: Vec<_> = u
        .chunks_mut(block)
        .zip(v.chunks_mut(block))
        .map(Mutex::new)
        .collect();
    pool.install(|| {
        rayon::broadcast(|worker| {
            if let Some(chunk) = chunks.get(worker.index()) {
                let mut pair = chunk.lock().expect("участок принадлежит одному потоку");
                let (left, right) = &mut *pair;
                for value in left.iter_mut().chain(right.iter_mut()) {
                    value.write(0.0);
                }
            }
        });
    });
    // SAFETY: длины равны, число пар участков не превышает число потоков.
    // broadcast завершил запись во все участки до преобразования в Vec.
    unsafe { (u.assume_init().into_vec(), v.assume_init().into_vec()) }
}

impl<'a> StripExchange<'a> {
    /// Все ранги готовят буферы один раз, используя пул своего процесса.
    pub fn new(ctx: &'a Context, grid: &Grid, pool: &'a ParallelContext) -> ProjectResult<Self> {
        let workspace = agree_result(
            ctx,
            LocalWorkspace::prepare(grid, ctx.rank(), ctx.size(), pool),
        )?;
        let (start, width) = split_grid(ctx.rank() as usize, ctx.size() as usize, grid);
        let owned_len = owned_node_columns(start, width).len() * grid.column_dofs();
        let (owned_u, owned_v) = prepare_owned(owned_len, pool);
        Ok(Self {
            from_left: prepare_receive_left_column(ctx, grid),
            to_right: prepare_send_right_column(ctx, grid),
            force_to_left: prepare_send_left_force(ctx, grid),
            force_from_right: prepare_recv_right_force(ctx, grid),
            columns: ColumnBuffers::new(ctx, grid),
            workspace,
            pool,
            owned_u,
            owned_v,
        })
    }

    pub(crate) fn pool(&self) -> &'a ParallelContext {
        self.pool
    }

    /// Умножить оператор на кусок полосы `u` и записать результат в `v`.
    pub fn apply(
        &mut self,
        operator: &(dyn Fn(&Grid, usize, usize, &[f64; 16]) -> ProjectResult<[f64; 16]> + Sync),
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
            &mut self.workspace,
            self.pool,
            Ok(()),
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
        operator: &(dyn Fn(&Grid, usize, usize, &[f64; 16]) -> ProjectResult<[f64; 16]> + Sync),
        grid: &Grid,
        ctx: &Context,
        free: &OwnedFree,
        x_short: &[f64],
        y_short: &mut [f64],
    ) -> ProjectResult<()> {
        // До обмена проверяем и выход, чтобы после возврата сил
        // ни один ранг не мог отдельно отказаться от сборки результата.
        let ready = if y_short.len() != free.len() || self.owned_v.len() != free.owned_len() {
            Err(ProjectError::DimensionMismatch(
                "apply_free: incompatible output or strip length".into(),
            ))
        } else {
            free.expand_into(x_short, &mut self.owned_u)
        };
        exchange_and_apply(
            operator,
            grid,
            ctx,
            self.from_left.as_mut(),
            self.to_right.as_mut(),
            self.force_to_left.as_mut(),
            self.force_from_right.as_mut(),
            &mut self.columns,
            &mut self.workspace,
            self.pool,
            ready,
            &self.owned_u,
            &mut self.owned_v,
        )?;
        free.restrict_into(&self.owned_v, y_short)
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

/// Записать свои силы в `v`, а силы левого стыка в `force_left`.
#[allow(clippy::too_many_arguments)]
fn mpi_operator(
    operator: &(dyn Fn(&Grid, usize, usize, &[f64; 16]) -> ProjectResult<[f64; 16]> + Sync),
    grid: &Grid,
    strip: Range<usize>,
    u: &[f64],
    left_column: &[f64],
    v: &mut [f64],
    force_left: &mut [f64],
    workspace: &mut LocalWorkspace,
    pool: &ParallelContext,
) -> ProjectResult<()> {
    workspace.fill_partials(grid, strip, u, left_column, operator, pool)?;
    workspace.reduce_into(v, force_left, pool)
}

/// Обменять перемещения, применить оператор и вернуть силы на стык.
#[allow(clippy::too_many_arguments)]
fn exchange_and_apply(
    operator: &(dyn Fn(&Grid, usize, usize, &[f64; 16]) -> ProjectResult<[f64; 16]> + Sync),
    grid: &Grid,
    ctx: &Context,
    from_left: Option<&mut PersistentRecv<'_>>,
    to_right: Option<&mut PersistentSend<'_>>,
    force_to_left: Option<&mut PersistentSend<'_>>,
    force_from_right: Option<&mut PersistentRecv<'_>>,
    buffers: &mut ColumnBuffers,
    workspace: &mut LocalWorkspace,
    pool: &ParallelContext,
    prepared: ProjectResult<()>,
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
    agree_result(ctx, prepared.and(ready))?;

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
        mpi_operator(
            operator,
            grid,
            start..start + width,
            u,
            left_u,
            v,
            force_left,
            workspace,
            pool,
        ),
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

#[cfg(test)]
mod tests {
    use super::{ParallelContext, owned_node_columns, prepare_owned};
    use crate::grid::Grid;

    use crate::DistributedOperatorsAndCheckpoint::distributed::split_grid;

    fn grid_with_columns(n_x: usize) -> Grid {
        let x: Vec<f64> = (0..=n_x).map(|i| i as f64).collect();
        Grid::new(&x, &[0.0, 1.0]).unwrap()
    }

    #[test]
    fn initializes_both_owned_fields_for_empty_short_and_uneven_strips() {
        for threads in [1, 3, 8] {
            let pool = ParallelContext::new(threads).unwrap();
            for n in [0, 1, 24, 65537] {
                let (u, v) = prepare_owned(n, &pool);
                assert_eq!(u.len(), n);
                assert_eq!(v.len(), n);
                assert!(u.iter().chain(&v).all(|&value| value == 0.0));
            }
        }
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
