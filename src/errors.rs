//! Ошибки постановки, файлов и численного решения.
//!
//! Модуль собирает сбои разбора, размеров, границ и итераций в один тип,
//! чтобы расчёт вернул причину, а не оборвался паникой.

use std::io;
pub type ProjectResult<T> = Result<T, ProjectError>;

#[derive(Debug, thiserror::Error)]
pub enum ProjectError {
    /// Численные сбои, например неконечные значения в решении.
    #[error("numerical error: {0}")]
    Numerical(String),
    /// Несовпадение размеров во входных данных.
    #[error("mismatch of dimensions: {0}")]
    DimensionMismatch(String),
    /// Обращение к индексу вне допустимого диапазона.
    #[error("out of bounds: {0}")]
    OutOfBounds(String),
    /// Обёрнутая [`std::io::Error`] операций с файлом или потоком.
    #[error("i/o error: {0}")]
    Io(#[from] io::Error),
    /// Недопустимые фрагменты в тексте постановки (нечисловые значения).
    #[error("parse error: {0}")]
    ParseInput(String),
    /// Недопустимые аргументы во входных данных.
    #[error("invalid arguments: {0}")]
    InvalidArgs(String),
    /// Итерационный метод исчерпал допустимое число итераций.
    #[error("iterative method is out of iterations: {0}")]
    OutOfIterations(String),
}

