//! Rectangle basis and bending stiffness.
//!
//! This module defines the 16 Bogner–Fox–Schmit functions and uses them
//! to form the bending contribution to the plate stiffness.
//!
//! - [`bfs`] — Hermite polynomials and basis values at a point of an element;
//! - [`bending`] — element stiffness matrix and its action on the plate.

pub mod bending;
pub mod bfs;
