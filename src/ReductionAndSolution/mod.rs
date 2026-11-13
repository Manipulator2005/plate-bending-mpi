//! Solution of the reduced system (without hinged supports) and recovery of the moments.
//!
//! The module evaluates dot products, solves the system by conjugate
//! gradients and recovers the moments from the computed deflection.
//!
//! - [`reduction`] — thread chunks, dot product, norm and axpy;
//! - [`pcg`] — preconditioned conjugate gradients;
//! - [`moments`] — second derivatives and moments of one rectangle.

pub mod moments;
pub mod pcg;
pub mod reduction;
