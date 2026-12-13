//! Обёртки MPI для распределённого расчёта и контрольной точки.
//!
//! Коллективные операции и среда берутся из крейта `mpi`. Чтение и запись файла
//! идут через `mpi::ffi`, потому что в `mpi` 0.8.2 нет безопасного MPI-IO.
//! Вызов из потока, который не инициализировал MPI, завершает программу.

mod bending;
mod context;
mod file;
mod layout;

pub use bending::{ActionTiming, Bending, Distribution, LocalMultiply, LocalWorkspace, NeighborDofs, RankCpus};
pub use context::{Context, Unavailable};
pub use file::{FileMode, FileSession, with_file};
pub use layout::component_offset;
