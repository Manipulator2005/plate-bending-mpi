use super::{format_row, FileInput, Scales};
use crate::errors::{ProjectError, ProjectResult};
use crate::grid::Grid;

use std::fs;
use std::io::{self, Write};
use std::path::Path;

/// Static fields saved after a stage-one run.
///
/// `displacement` is the full dimensionless solution vector.
pub struct StageOneResult<'a> {
    pub input: &'a FileInput,
    pub displacement: &'a [f64],
    /// \(M_x, M_y, M_{xy}\) at the center of each rectangle, index `i + n_x * j`.
    pub moments: &'a [[f64; 3]],
    /// Full residual \(Kd - f\), including reactions at the fixed degrees of freedom.
    pub reactions: &'a [f64],
    pub residual: f64,
    pub seconds: f64,
}

pub fn write_output(path: Option<&Path>, content: &str) -> ProjectResult<()> {
    match path {
        Some(path) => fs::write(path, content)?,
        None => {
            let mut stdout = io::stdout().lock();
            stdout.write_all(content.as_bytes())?;
        }
    }
    Ok(())
}

pub fn save_stage_one(path: Option<&Path>, result: &StageOneResult<'_>) -> ProjectResult<()> {
    write_output(path, &format_stage_one(result)?)
}

pub fn format_stage_one(result: &StageOneResult<'_>) -> ProjectResult<String> {
    let grid = result.input.data.grid();
    let n_dofs = grid.n_dofs();
    let n_rect = grid.n_x() * grid.n_y();
    expect_length("reactions", result.reactions, n_dofs)?;
    expect_length("moments", result.moments, n_rect)?;
    if !result.residual.is_finite() || !result.seconds.is_finite() || result.seconds < 0.0 {
        return Err(ProjectError::InvalidArgs(
            "residual must be finite and seconds must be finite and nonnegative".into(),
        ));
    }

    let mut text = super::input::format_input(result.input);
    text.push_str(&format_scales(result.input.scales));
    text.push_str(&format!("residual {}\n", result.residual));
    text.push_str(&format!("seconds {}\n", result.seconds));
    text.push_str(&format_deflection(grid, result.displacement)?);
    text.push_str("reactions\n");
    text.push_str(&format_row(result.reactions));
    text.push('\n');
    text.push_str("moments\n");
    for triple in result.moments {
        text.push_str(&format!("{} {} {}\n", triple[0], triple[1], triple[2]));
    }
    Ok(text)
}

/// Write \(w, w_x, w_y, w_{xy}\) at every grid node.
///
/// `displacement` has four entries per node, in that order.
/// Each line is `x y w wx wy wxy` on the dimensionless grid.
pub fn format_deflection(grid: &Grid, displacement: &[f64]) -> ProjectResult<String> {
    expect_length("displacement", displacement, grid.n_dofs())?;
    let mut text = String::from("deflection\nx y w wx wy wxy\n");
    for j in 0..grid.y_lines().len() {
        for i in 0..grid.x_lines().len() {
            let [w, wx, wy, wxy] = grid.node_dofs(i, j)?;
            text.push_str(&format!(
                "{} {} {} {} {} {}\n",
                grid.x_lines()[i],
                grid.y_lines()[j],
                displacement[w],
                displacement[wx],
                displacement[wy],
                displacement[wxy],
            ));
        }
    }
    Ok(text)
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
    use super::{format_deflection, format_stage_one, StageOneResult};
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
        assert!(format_stage_one(&StageOneResult {
            input: &input,
            displacement: &displacement,
            moments: &[[0.0, 0.0, 0.0]],
            reactions: &reactions,
            residual: 0.0,
            seconds: 0.0,
        })
        .is_err());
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
}
