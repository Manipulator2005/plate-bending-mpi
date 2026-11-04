//! Text problem, PMF grid and the stage-one result file.
//!
//! `input` reads the problem and makes it dimensionless.
//! `pmf` recovers the coordinate lines and `r3_material` from a grid file.
//! `output` writes the stage-one result to its own text file or to standard output.

use std::path::Path;

mod input;
mod output;
mod pmf;

pub use input::{load_input, parse_input, save_input};
pub use output::{StageOneResult, format_stage_one, save_stage_one, write_stage_one};

/// Scales taken from the input before the problem is made dimensionless.
///
/// \(L_0=\max(L_x,L_y)\), \(D_0=D\), \(m_0=\rho h\), \(W_0=1\).
/// They are stored with the result and are not used again inside the solver.
#[derive(Debug, Clone, Copy)]
pub struct Scales {
    pub l0: f64,
    pub d0: f64,
    pub m0: f64,
    pub w0: f64,
}

/// Dimensionless problem together with the scales of the original input.
#[derive(Debug, Clone)]
pub struct FileInput {
    pub data: crate::data::Data,
    pub scales: Scales,
}

pub(super) fn is_pmf(path: &Path) -> bool {
    path.extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("pmf"))
}

pub(super) fn format_row(values: &[f64]) -> String {
    values
        .iter()
        .map(|value| value.to_string())
        .collect::<Vec<_>>()
        .join(" ")
}
