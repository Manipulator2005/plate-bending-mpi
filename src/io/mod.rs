//! Текстовая постановка, сетка PMF и файл результата первого этапа.
//!
//! `input` читает постановку и делает её безразмерной.
//! `pmf` восстанавливает координатные линии и `r3_material` из файла сетки.
//! `inmost` проверяет ту же геометрию через интерфейс INMOST.
//! `output` пишет результат первого этапа в отдельный текстовый файл или в стандартный вывод.

use std::path::Path;

mod input;
mod output;
mod pmf;

pub use crate::ViscousFormAndNuma::inmost::{
    OrderedPlate, load_plate, plate_from_geometry, save_plate,
};
pub use input::{load_input, parse_input, save_input};
pub use output::{StageOneResult, format_stage_one, save_stage_one, write_stage_one};

/// Масштабы, взятые из входа до обезразмеривания постановки.
///
/// \(L_0=\max(L_x,L_y)\), \(D_0=D\), \(m_0=\rho h\), \(W_0=1\).
/// Они хранятся вместе с результатом и внутри решателя больше не используются.
#[derive(Debug, Clone, Copy)]
pub struct Scales {
    pub l0: f64,
    pub d0: f64,
    pub m0: f64,
    pub w0: f64,
}

/// Безразмерная постановка вместе с масштабами исходного входа.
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
