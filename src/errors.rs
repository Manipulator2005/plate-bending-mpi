//! Errors of the problem statement, of files and of the numerical solution.
//!
//! The module gathers parse, size, bounds and iteration failures into one
//! type, so a run returns a reason instead of panicking.

use std::io;
pub type ProjectResult<T> = Result<T, ProjectError>;

#[derive(Debug, thiserror::Error)]
pub enum ProjectError {
    /// Numerical errors, e.g., non-finite values in the solution.
    #[error("numerical error: {0}")]
    Numerical(String),
    /// Dimensional mismatches in the input data.
    #[error("mismatch of dimensions: {0}")]
    DimensionMismatch(String),
    /// Access to indices outside the valid range.
    #[error("out of bounds: {0}")]
    OutOfBounds(String),
    /// Wrapped [`std::io::Error`] from file or stream operations.
    #[error("i/o error: {0}")]
    Io(#[from] io::Error),
    /// Invalid tokens in the signal text (non-numeric values).
    #[error("parse error: {0}")]
    ParseInput(String),
    /// Invalid arguments in the input data.
    #[error("invalid arguments: {0}")]
    InvalidArgs(String),
    /// Iterative method is out of iterations.
    #[error("iterative method is out of iterations: {0}")]
    OutOfIterations(String),
}

