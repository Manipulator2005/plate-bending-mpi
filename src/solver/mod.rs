//! Статическое решение первого этапа и линейное решение второго этапа на полосе.
//!
//! - [`solve`] — статический изгиб;
//! - [`solve_owned`] — система на свободных неизвестных своего ранга;
//! - [`jacobi`] — диагональ предобусловливателя на этих номерах;
//! - [`execute`] — цикл по времени. Шаг Ньюмарка и энергия лежат в [`crate::tmp`];
//! - [`report`] — строки шага, итог отрезка и прогиб в центральном узле.

mod solver_bending;

use crate::DistributedOperatorsAndCheckpoint::{report, solver_vibrations};

pub use report::Segment;
pub use solver_bending::{Solution, solve};
pub(crate) use solver_vibrations::execute;
pub use solver_vibrations::{jacobi, solve_owned};
