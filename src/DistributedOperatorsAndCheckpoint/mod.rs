//! Распределённые операторы, предобусловливание и контрольная точка.
//!
//! Модуль делит столбцы элементов между процессами, применяет операторы
//! на полосе с обменом ореола, решает укороченную систему на своих
//! неизвестных и пишет полную контрольную точку через MPI-IO.
//!
//! - [`distributed`] — полосы элементов и обмен стыковым столбцом;
//! - [`distributed_operator`] — действие оператора на узлах ранга;

pub mod distributed;
pub mod distributed_operator;

pub use distributed::{
    prepare_receive_left_column, prepare_send_right_column, receive_left_column, send_right_column,
};
pub use distributed_operator::mpi_operator;
