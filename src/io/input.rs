use super::{format_row, FileInput, Scales};
use crate::data::Data;
use crate::errors::{ProjectError, ProjectResult};
use crate::grid::Grid;

use std::fs;
use std::io::{self, Read};
use std::path::Path;

pub fn read_input(path: Option<&Path>) -> ProjectResult<String> {
    match path {
        Some(path) => Ok(fs::read_to_string(path)?),
        None => {
            let mut buffer = String::new();
            io::stdin().read_to_string(&mut buffer)?;
            Ok(buffer)
        }
    }
}

pub fn load_input(path: Option<&Path>) -> ProjectResult<FileInput> {
    parse_input(&read_input(path)?)
}

pub fn save_input(path: Option<&Path>, input: &FileInput) -> ProjectResult<()> {
    super::output::write_output(path, &format_input(input))
}

/// Read the text, choose scales from that problem, then store the dimensionless `Data`.
///
/// Required keys: `x`, `y`, `D`, `nu`, `pillow`, `ks`, `load`, `q`.
/// `pillow` and `load` are `x0 x1 y0 y1`. `density` defaults to 1.
/// Blank lines and `#` comments are ignored.
pub fn parse_input(text: &str) -> ProjectResult<FileInput> {
    let data = parse_data(text)?;
    let scales = scales_of(&data);
    let data = data.scale(scales.l0, scales.d0, scales.m0, scales.w0)?;
    Ok(FileInput { data, scales })
}

pub fn format_input(input: &FileInput) -> String {
    let data = &input.data;
    let grid = data.grid();
    let pillow = data.pillow();
    let load = data.load();
    format!(
        "\
x {x}
y {y}
D {flexural}
nu {nu}
density {density}
pillow {px0} {px1} {py0} {py1}
ks {ks}
load {lx0} {lx1} {ly0} {ly1}
q {q}
",
        x = format_row(grid.x_lines()),
        y = format_row(grid.y_lines()),
        flexural = data.flexural(),
        nu = data.nu(),
        density = data.density(),
        px0 = pillow.x0(),
        px1 = pillow.x1(),
        py0 = pillow.y0(),
        py1 = pillow.y1(),
        ks = data.ks(),
        lx0 = load.x0(),
        lx1 = load.x1(),
        ly0 = load.y0(),
        ly1 = load.y1(),
        q = data.q(),
    )
}

fn parse_data(text: &str) -> ProjectResult<Data> {
    let mut x = None;
    let mut y = None;
    let mut flexural = None;
    let mut nu = None;
    let mut density = None;
    let mut pillow = None;
    let mut ks = None;
    let mut load = None;
    let mut q = None;

    for (index, raw) in text.lines().enumerate() {
        let line_no = index + 1;
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let (key, values) = split_record(line, line_no)?;
        match key {
            "x" => assign(&mut x, values, "x", line_no)?,
            "y" => assign(&mut y, values, "y", line_no)?,
            "D" => assign(&mut flexural, one(values, "D", line_no)?, "D", line_no)?,
            "nu" => assign(&mut nu, one(values, "nu", line_no)?, "nu", line_no)?,
            "density" => assign(
                &mut density,
                one(values, "density", line_no)?,
                "density",
                line_no,
            )?,
            "pillow" => assign(&mut pillow, four(values, "pillow", line_no)?, "pillow", line_no)?,
            "ks" => assign(&mut ks, one(values, "ks", line_no)?, "ks", line_no)?,
            "load" => assign(&mut load, four(values, "load", line_no)?, "load", line_no)?,
            "q" => assign(&mut q, one(values, "q", line_no)?, "q", line_no)?,
            other => {
                return Err(ProjectError::ParseInput(format!(
                    "unknown key {other} on line {line_no}"
                )));
            }
        }
    }

    let grid = Grid::new(&required(x, "x")?, &required(y, "y")?)?;
    Data::new(
        grid,
        required(flexural, "D")?,
        required(nu, "nu")?,
        density.unwrap_or(1.0),
        required(pillow, "pillow")?,
        required(ks, "ks")?,
        required(load, "load")?,
        required(q, "q")?,
    )
}

fn scales_of(data: &Data) -> Scales {
    let grid = data.grid();
    Scales {
        l0: grid.lx().max(grid.ly()),
        d0: data.flexural(),
        m0: data.density(),
        w0: 1.0,
    }
}

fn split_record(line: &str, line_no: usize) -> ProjectResult<(&str, Vec<f64>)> {
    let mut parts = line.split_whitespace();
    let key = parts.next().ok_or_else(|| {
        ProjectError::ParseInput(format!("empty record on line {line_no}"))
    })?;
    let key = key.trim_end_matches(':');
    if key.is_empty() {
        return Err(ProjectError::ParseInput(format!(
            "missing key on line {line_no}"
        )));
    }
    let mut values = Vec::new();
    for token in parts {
        let value = token.parse::<f64>().map_err(|_| {
            ProjectError::ParseInput(format!("cannot parse {token} on line {line_no}"))
        })?;
        values.push(value);
    }
    Ok((key, values))
}

fn one(values: Vec<f64>, key: &str, line_no: usize) -> ProjectResult<f64> {
    if values.len() != 1 {
        return Err(ProjectError::ParseInput(format!(
            "key {key} on line {line_no} expects one number"
        )));
    }
    Ok(values[0])
}

fn four(values: Vec<f64>, key: &str, line_no: usize) -> ProjectResult<[f64; 4]> {
    if values.len() != 4 {
        return Err(ProjectError::ParseInput(format!(
            "key {key} on line {line_no} expects four numbers"
        )));
    }
    Ok([values[0], values[1], values[2], values[3]])
}

fn assign<T>(slot: &mut Option<T>, value: T, key: &str, line_no: usize) -> ProjectResult<()> {
    if slot.is_some() {
        return Err(ProjectError::ParseInput(format!(
            "duplicate key {key} on line {line_no}"
        )));
    }
    *slot = Some(value);
    Ok(())
}

fn required<T>(value: Option<T>, key: &str) -> ProjectResult<T> {
    value.ok_or_else(|| ProjectError::ParseInput(format!("missing key {key}")))
}

#[cfg(test)]
mod tests {
    use super::{format_input, parse_input};
    use std::fs;
    use std::path::PathBuf;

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
    fn stage_one_text_builds_the_problem() {
        let input = parse_input(STAGE_ONE).expect("stage-one text");
        assert_eq!(input.data.flexural(), 1.0);
        assert_eq!(input.data.density(), 1.0);
        assert_eq!(input.scales.l0, 1.0);
        assert_eq!(input.scales.d0, 1.0);
        assert_eq!(input.scales.m0, 1.0);
        assert_eq!(input.scales.w0, 1.0);
        assert!(input.data.on_load(1, 2).unwrap());
        assert!(!input.data.on_pillow(0, 0).unwrap());
    }

    #[test]
    fn parsed_problem_is_scaled_by_the_input_maxima() {
        let text = "\
x 0 2
y 0 0.5
D 4
nu 0.3
density 3
pillow 0 2 0 0.5
ks 8
load 0 2 0 0.5
q 1
";
        let input = parse_input(text).unwrap();
        assert_eq!(input.scales.l0, 2.0);
        assert_eq!(input.scales.d0, 4.0);
        assert_eq!(input.scales.m0, 3.0);
        assert_eq!(input.scales.w0, 1.0);
        assert_eq!(input.data.grid().lx(), 1.0);
        assert_eq!(input.data.grid().ly(), 0.25);
        assert_eq!(input.data.flexural(), 1.0);
        assert_eq!(input.data.density(), 1.0);
        assert_eq!(input.data.q(), 4.0);
        assert_eq!(input.data.ks(), 32.0);
    }

    #[test]
    fn formatted_input_parses_back() {
        let input = parse_input(STAGE_ONE).unwrap();
        let again = parse_input(&format_input(&input)).unwrap();
        assert_eq!(again.data.grid().x_lines(), input.data.grid().x_lines());
        assert_eq!(again.data.q(), input.data.q());
        assert_eq!(again.data.ks(), input.data.ks());
        assert_eq!(again.scales.w0, input.scales.w0);
    }

    #[test]
    fn missing_and_broken_records_are_rejected() {
        assert!(parse_input("x 0 1\ny 0 1\n").is_err());
        assert!(parse_input(&STAGE_ONE.replace("D 1", "D not-a-number")).is_err());
        assert!(parse_input(&STAGE_ONE.replace(
            "pillow 0.2 0.8 0.25 0.75",
            "pillow 0.1 0.8 0.25 0.75"
        ))
        .is_err());
    }

    #[test]
    fn file_roundtrip() {
        let input = parse_input(STAGE_ONE).unwrap();
        let path: PathBuf = std::env::temp_dir().join("plate-bending-io-test.txt");
        super::save_input(Some(&path), &input).unwrap();
        let loaded = super::load_input(Some(&path)).unwrap();
        fs::remove_file(&path).unwrap();
        assert_eq!(loaded.data.nu(), input.data.nu());
        assert_eq!(loaded.data.pillow().x0(), input.data.pillow().x0());
    }
}
