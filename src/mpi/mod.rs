//! Обёртки MPI для распределённого расчёта и контрольной точки.
//!
//! Коллективные операции и среда берутся из крейта `mpi`. Чтение и запись файла
//! и persistent point-to-point идут через `mpi::ffi`: в `mpi` 0.8.2 нет
//! безопасного MPI-IO и нет раздела persistent requests.
//! Вызов из потока, который не инициализировал MPI, завершает программу.

mod context;
mod file;
mod layout;
mod persistent;

pub use crate::ViscousFormAndNuma::{
    ActionTiming, Bending, Distribution, InverseDiagonal, LocalMultiply, LocalWorkspace,
    NeighborDofs, RankCpus,
};
pub use context::{Context, Unavailable};
pub use file::{FileMode, FileSession, with_file};
pub use layout::component_offset;
pub use persistent::{PersistentRecv, PersistentSend};
