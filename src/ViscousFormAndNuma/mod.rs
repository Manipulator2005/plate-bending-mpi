//! Вязкая форма, распределённый изгиб, размещение данных и геометрия INMOST.

mod action;
mod diagonal;
mod distribution;
mod exchange;
pub mod inmost;
pub mod viscous;
mod workspace;

pub use crate::data::Bending;
pub use action::{ActionTiming, LocalMultiply};
pub use diagonal::InverseDiagonal;
pub use distribution::{Distribution, NeighborDofs};
pub use workspace::{LocalWorkspace, RankCpus};
