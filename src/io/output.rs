use super::{FileInput, Scales, format_row, is_pmf};
use crate::errors::{ProjectError, ProjectResult};
use crate::grid::Grid;

use std::fs;
use std::io::{self, Write};
use std::path::Path;

/// Статические поля, сохранённые после расчёта первого этапа.
///
/// `displacement` — полный безразмерный вектор решения.
pub struct StageOneResult<'a> {
    pub input: &'a FileInput,
    pub displacement: &'a [f64],
    /// \(M_x, M_y, M_{xy}\) в центре каждого прямоугольника, индекс `i + n_x * j`.
    pub moments: &'a [[f64; 3]],
    /// Полная невязка \(Kd - f\), включая реакции на закреплённых степенях свободы.
    pub reactions: &'a [f64],
    pub residual: f64,
    pub seconds: f64,
}

/// Записать результат первого этапа в `path` или в стандартный вывод, если пути нет.
///
/// Текст в обоих случаях один. Путь `.pmf` отклоняется, см. [`save_stage_one`].
pub fn write_stage_one(path: Option<&Path>, result: &StageOneResult<'_>) -> ProjectResult<()> {
    match path {
        Some(path) => save_stage_one(path, result),
        None => write_text(&mut io::stdout().lock(), &format_stage_one(result)?),
    }
}

fn write_text(writer: &mut impl Write, text: &str) -> ProjectResult<()> {
    writer.write_all(text.as_bytes())?;
    writer.flush()?;
    Ok(())
}

/// Записать результат первого этапа в отдельный текстовый файл.
///
/// Путь — файл результата. Путь `.pmf` отклоняется: файлы сеток остаются входом.
pub fn save_stage_one(path: &Path, result: &StageOneResult<'_>) -> ProjectResult<()> {
    if is_pmf(path) {
        return Err(ProjectError::InvalidArgs(
            "stage-one result is written to its own text file, not to a grid file".into(),
        ));
    }
    fs::write(path, format_stage_one(result)?)?;
    Ok(())
}

pub fn format_stage_one(result: &StageOneResult<'_>) -> ProjectResult<String> {
    let grid = result.input.data.grid();
    expect_length("reactions", result.reactions, grid.n_dofs())?;
    expect_length("moments", result.moments, grid.n_x() * grid.n_y())?;
    if !result.residual.is_finite() || !result.seconds.is_finite() || result.seconds < 0.0 {
        return Err(ProjectError::InvalidArgs(
            "residual must be finite and seconds must be finite and nonnegative".into(),
        ));
    }

    let mut text = super::input::format_input(result.input);
    text.push_str(&format_scales(result.input.scales));
    text.push_str(&format!(
        "residual {}\nseconds {}\n",
        result.residual, result.seconds
    ));
    text.push_str(&format_deflection(grid, result.displacement)?);
    text.push_str("reactions\n");
    text.push_str(&format_row(result.reactions));
    text.push('\n');
    text.push_str(&format_moments(result.moments));
    Ok(text)
}

/// Записать \(w, w_x, w_y, w_{xy}\) в каждом узле сетки.
///
/// В `displacement` на узел приходится четыре числа, в этом порядке.
/// Каждая строка — `x y w wx wy wxy` на безразмерной сетке.
fn format_deflection(grid: &Grid, displacement: &[f64]) -> ProjectResult<String> {
    expect_length("displacement", displacement, grid.n_dofs())?;
    let mut text = String::from("deflection\nx y w wx wy wxy\n");
    for j in 0..grid.y_lines().len() {
        for i in 0..grid.x_lines().len() {
            let x = grid.x_lines()[i];
            let y = grid.y_lines()[j];
            let [w, wx, wy, wxy] = grid.node_dofs(i, j)?;
            text.push_str(&format!(
                "{x} {y} {} {} {} {}\n",
                displacement[w], displacement[wx], displacement[wy], displacement[wxy],
            ));
        }
    }
    Ok(text)
}

fn format_moments(moments: &[[f64; 3]]) -> String {
    let mut text = String::from("moments\n");
    for [mx, my, mxy] in moments {
        text.push_str(&format!("{mx} {my} {mxy}\n"));
    }
    text
}

fn format_scales(scales: Scales) -> String {
    format!(
        "L0 {}\nD0 {}\nm0 {}\nW0 {}\n",
        scales.l0, scales.d0, scales.m0, scales.w0
    )
}

fn expect_length<T>(name: &str, values: &[T], n: usize) -> ProjectResult<()> {
    if values.len() != n {
        return Err(ProjectError::DimensionMismatch(format!(
            "{name} must have length {n}"
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{StageOneResult, format_deflection, format_stage_one};
    use crate::io::parse_input;

    const STAGE_ONE: &str = "\
x 0 0.2 0.5 0.8 1
y 0 0.25 0.5 0.75 1
D 1
nu 0.3
pillow 0.2 0.8 0.25 0.75
ks 10
load 0.2 0.5 0.5 0.75
q 1
";

    #[test]
    fn stage_one_result_mentions_scales_and_fields() {
        let input = parse_input(STAGE_ONE).unwrap();
        let n = input.data.grid().n_dofs();
        let displacement = vec![0.0; n];
        let reactions = vec![0.0; n];
        let moments = vec![[0.0, 0.0, 0.0]; 16];
        let text = format_stage_one(&StageOneResult {
            input: &input,
            displacement: &displacement,
            moments: &moments,
            reactions: &reactions,
            residual: 0.5,
            seconds: 0.01,
        })
        .unwrap();
        assert!(text.contains("L0 1"));
        assert!(text.contains("residual 0.5"));
        assert!(text.contains("x y w wx wy wxy"));
        assert!(text.contains("moments"));
        assert!(
            format_stage_one(&StageOneResult {
                input: &input,
                displacement: &displacement,
                moments: &[[0.0, 0.0, 0.0]],
                reactions: &reactions,
                residual: 0.0,
                seconds: 0.0,
            })
            .is_err()
        );
    }

    #[test]
    fn deflection_lists_nodal_values_from_the_vector() {
        let input = parse_input(
            "\
x 0 1
y 0 1
D 1
nu 0.3
density 1
pillow 0 1 0 1
ks 0
load 0 1 0 1
q 1
",
        )
        .unwrap();
        let grid = input.data.grid();
        let mut displacement = vec![0.0; grid.n_dofs()];
        let [w, wx, wy, wxy] = grid.node_dofs(1, 1).unwrap();
        displacement[w] = 10.0;
        displacement[wx] = 20.0;
        displacement[wy] = 30.0;
        displacement[wxy] = 40.0;
        let text = format_deflection(grid, &displacement).unwrap();
        assert!(text.contains("1 1 10 20 30 40"));
        assert!(format_deflection(grid, &[0.0]).is_err());
    }

    #[test]
    fn stage_one_result_is_its_own_file() {
        let input = parse_input(STAGE_ONE).unwrap();
        let n = input.data.grid().n_dofs();
        let path = std::env::temp_dir().join("plate-bending-stage-one.txt");
        let result = StageOneResult {
            input: &input,
            displacement: &vec![0.0; n],
            moments: &vec![[0.0, 0.0, 0.0]; 16],
            reactions: &vec![0.0; n],
            residual: 0.5,
            seconds: 0.01,
        };
        super::save_stage_one(&path, &result).unwrap();
        let text = std::fs::read_to_string(&path).unwrap();
        std::fs::remove_file(&path).unwrap();
        assert_eq!(text, format_stage_one(&result).unwrap());
        assert!(text.starts_with("x "));
        assert!(super::save_stage_one(std::path::Path::new("result.pmf"), &result).is_err());
        assert!(super::write_stage_one(Some(std::path::Path::new("result.pmf")), &result).is_err());
    }

    #[test]
    fn stream_gets_the_same_text_as_the_file() {
        let input = parse_input(STAGE_ONE).unwrap();
        let n = input.data.grid().n_dofs();
        let result = StageOneResult {
            input: &input,
            displacement: &vec![0.0; n],
            moments: &vec![[0.0, 0.0, 0.0]; 16],
            reactions: &vec![0.0; n],
            residual: 0.5,
            seconds: 0.01,
        };
        let mut stream = Vec::new();
        super::write_text(&mut stream, &format_stage_one(&result).unwrap()).unwrap();
        assert_eq!(
            String::from_utf8(stream).unwrap(),
            format_stage_one(&result).unwrap()
        );
    }
}
