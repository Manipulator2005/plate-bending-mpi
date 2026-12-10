//! Распределённые операторы, предобусловливание и контрольная точка.
//!
//! Модуль делит столбцы элементов между процессами, применяет операторы
//! на полосе с обменом ореола, решает укороченную систему на своих
//! неизвестных и пишет полную контрольную точку через MPI-IO.
//!
//! - [`distribution`] — полосы элементов, владение узлами и ореол;

pub mod distribution;

pub use distribution::{
    mpi_operator, prepare_receive_left_column, prepare_send_right_column, receive_left_column,
    send_right_column,
};
