//! Load, pillow, hinge and assembly of the stage-one system.
//!
//! The module turns patches and boundary conditions into vectors and into
//! the action of the full stiffness, then leaves the solver only the free numbers.
//!
//! - [`bc`] — hinge mask: free and fixed numbers;
//! - [`load`] — right-hand side from the transverse pressure;
//! - [`support`] — stiffness of the elastic pillow;
//! - [`operator`] — full stiffness, bending together with the pillow;
//! - [`parallel`] — element assembly without races between threads;
//! - [`free`] — reduced system on the free numbers;
//! - [`reactions`] — support reactions and transverse force balance.

pub mod bc;
pub mod free;
pub mod load;
pub mod operator;
pub mod parallel;
pub mod reactions;
pub mod support;
