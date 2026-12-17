//! Разрез пластины по рангам для умножения на `K` и на `C_b`.

mod action;
mod diagonal;
mod distribution;
mod exchange;
mod workspace;

pub use crate::data::Bending;
pub use action::{ActionTiming, LocalMultiply};
pub use diagonal::InverseDiagonal;
pub use distribution::{Distribution, NeighborDofs};
pub use workspace::{LocalWorkspace, RankCpus};
