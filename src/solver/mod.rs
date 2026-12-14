//! Статическое решение первого этапа и линейное решение второго этапа на полосе.
//!
//! - [`solve`] — статический изгиб;
//! - [`solve_owned`] — система на свободных неизвестных своего ранга;
//! - [`jacobi`] — диагональ предобусловливателя на этих номерах;
//! - [`execute`] — цикл по времени. Шаг Ньюмарка, энергия и отчёт лежат в [`crate::tmp`].

mod solver_bending;
mod solver_vibrations;

pub use solver_bending::{Solution, solve};
pub(crate) use solver_vibrations::execute;
pub use solver_vibrations::{jacobi, solve_owned};
