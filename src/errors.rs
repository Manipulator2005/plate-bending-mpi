use std::io;
pub type ProjectResult<T> = Result<T, ProjectError>;

#[derive(Debug, thiserror::Error)]
pub enum ProjectError {
    #[error("numerical error: {0}")]
    Numerical(String),
    #[error("mismatch of dimensions: {0}")]
    DimensionMismatch(String),
    #[error("out of bounds: {0}")]
    OutOfBounds(String),
    /// Wrapped [`std::io::Error`] from file or stream operations.
    #[error("i/o error: {0}")]
    Io(#[from] io::Error),
    /// Invalid tokens in the signal text (non-numeric values).
    #[error("parse error: {0}")]
    ParseInput(String),
    #[error("invalid arguments: {0}")]
    InvalidArgs(String),
    #[error("iterational method is out of iterations: {0}")]
    OutOfIterations(String),
}

