pub type ProjectResult<T> = Result<T, ProjectError>;

#[derive(Debug, thiserror::Error)]
pub enum ProjectError {
    #[error("numerical error: {0}")]
    Numerical(String),
    #[error("mismatch of dimensions: {0}")]
    DimensionMismatch(String),
    #[error("out of bounds: {0}")]
    OutOfBounds(String),
    #[error("can't use &mut and & at once as arguments for a function: {0}")]
    BorrowError(String),
    /// Invalid tokens in the signal text (non-numeric values).
    #[error("parse error: {0}")]
    ParseInput(String),
    #[error("invalid arguments: {0}")]
    InvalidArgs(String),
    #[error("MATLAB .mat error: {0}")]
    MatFormat(String),
}
