//! Распределённые операторы, предобусловливание и контрольная точка.
//!
//! Модуль делит столбцы элементов между процессами, применяет операторы
//! на полосе с обменом ореола, решает укороченную систему на своих
//! неизвестных и пишет полную контрольную точку через MPI-IO.
//!
//! - [`distributed`] — полосы элементов и обмен стыковым столбцом;
//! - [`distributed_operator`] — действие оператора на узлах ранга
//!   и возврат сил на стык;
//! - [`owned_free`] — свободные неизвестные шарнира на полосе;
//! - [`distributed_pcg`] — PCG на своих неизвестных со суммой скаляров по MPI;
//! - [`checkpoint`] — запись и чтение `d`, `v`, `a` по глобальным номерам;

pub mod checkpoint;
pub mod distributed;
pub mod distributed_operator;
pub mod distributed_pcg;
pub mod owned_free;

pub use checkpoint::{
    CheckpointHeader, CheckpointRecord, CheckpointState, HEADER_LEN, read_checkpoint,
    write_checkpoint,
};
pub use distributed::{
    prepare_receive_left_column, prepare_recv_right_force, prepare_send_left_force,
    prepare_send_right_column,
};
pub use distributed_operator::{ElementForce, StripExchange, apply_mpi_operator, owned_local_dof};
pub use distributed_pcg::{PcgWorkspace, pcg_solve};
pub use owned_free::OwnedFree;
