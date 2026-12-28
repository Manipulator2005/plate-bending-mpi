//! Распределённые операторы, предобусловливание и контрольная точка.
//!
//! Модуль делит столбцы элементов между процессами, применяет операторы
//! на полосе с обменом ореола, решает укороченную систему на своих
//! неизвестных и пишет полную контрольную точку через MPI-IO.
//!
//! - [`distributed`] — полосы элементов и обмен стыковым столбцом;
//! - [`distributed_operator`] — действие оператора на узлах ранга
//!   и возврат сил на стык;
//! - [`local_workspace`] — буферы локальной сборки сил;
//! - [`owned_free`] — свободные неизвестные шарнира на полосе;
//! - [`distributed_pcg`] — PCG на своих неизвестных со суммой скаляров по MPI;
//! - [`checkpoint`] — запись и чтение `d`, `v`, `a` по глобальным номерам;

use crate::errors::{ProjectError, ProjectResult};
use crate::mpi::Context;

/// Вклад одного элемента в локальную сборку.
pub type ElementOperator<'a> =
    dyn Fn(&crate::grid::Grid, usize, usize, &[f64; 16]) -> ProjectResult<[f64; 16]> + Sync + 'a;

pub mod checkpoint;
pub mod distributed;
pub mod distributed_operator;
pub mod distributed_pcg;
pub mod local_workspace;
pub mod owned_free;
pub(crate) mod report;
pub(crate) mod solver_vibrations;

pub use checkpoint::{
    CheckpointHeader, CheckpointState, HEADER_LEN, read_checkpoint, write_checkpoint,
};
pub use distributed::{
    prepare_receive_left_column, prepare_recv_right_force, prepare_send_left_force,
    prepare_send_right_column,
};
pub use distributed_operator::{StripExchange, owned_local_dof};
pub use distributed_pcg::{PcgWorkspace, pcg_solve};
pub use local_workspace::LocalWorkspace;
pub use owned_free::OwnedFree;

/// Все ранги вызывают функцию в одном порядке до следующего обмена.
/// При общем успехе каждый получает своё значение. При отказе сохраняем
/// локальную ошибку, а остальным сообщаем об отказе другого процесса.
pub fn agree_result<T>(ctx: &Context, local: ProjectResult<T>) -> ProjectResult<T> {
    if ctx.allreduce_sum(if local.is_err() { 1.0 } else { 0.0 }) == 0.0 {
        return local;
    }
    match local {
        Err(error) => Err(error),
        Ok(_) => Err(ProjectError::InvalidArgs(
            "один из процессов отверг распределённую операцию".into(),
        )),
    }
}
