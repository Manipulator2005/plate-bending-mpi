//! Разрез пластины по рангам для умножения на `K` и на `C_b`.

mod action;
mod diagonal;
mod distribution;
mod exchange;
mod workspace;

pub use action::{ActionTiming, Bending, LocalMultiply};
pub use diagonal::InverseDiagonal;
pub use distribution::{Distribution, NeighborDofs};
pub use workspace::{LocalWorkspace, RankCpus};
