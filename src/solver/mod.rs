//! Статическое решение первого этапа и линейное решение второго этапа на полосе.
//!
//! - [`solve`] — статический изгиб;
//! - [`solve_owned`] — система на свободных неизвестных своего ранга.

mod solver_bending;
mod solver_vibrations;

pub use solver_bending::{Solution, solve};
pub use solver_vibrations::solve_owned;
