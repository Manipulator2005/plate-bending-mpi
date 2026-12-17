//! Текст постановки и сетка `.pmf`, затем безразмерные `Data`.
//!
//! Текстовый файл перечисляет `x`, `y`, `D`, `nu`, `pillow`, `ks`, `load` и `q`.
//! `grid <путь>` берёт линии через INMOST, а материал — из атрибута сетки.
//! Один файл `.pmf` не задаёт подушку и нагрузку: обе площадки покрывают пластину,
//! `ks` равен 0 и `q` равен 0. Вязкость равна нулю. Масштабы берутся из этой
//! постановки, и `Data` обезразмеривается до возврата.

use super::{FileInput, Scales, format_row, is_pmf};
use crate::data::{Bending, Data, ProblemParameters};
use crate::errors::{ProjectError, ProjectResult};
use crate::grid::Grid;

use std::fs;
use std::path::{Path, PathBuf};

/// Прочитать постановку из текстового файла или из сетки PMF.
///
/// Путь `grid` внутри текста отсчитывается от каталога самого текстового файла.
pub fn load_input(path: &Path) -> ProjectResult<FileInput> {
    if is_pmf(path) {
        return problem_from_mesh(path);
    }
    let text = fs::read_to_string(path)?;
    parse_text(&text, path.parent())
}

/// Записать безразмерную постановку текстом.
pub fn save_input(path: &Path, input: &FileInput) -> ProjectResult<()> {
    fs::write(path, format_input(input))?;
    Ok(())
}

/// Разобрать текст постановки, выбрать из него масштабы и сохранить безразмерные `Data`.
///
/// `pillow` и `load` задаются как `x0 x1 y0 y1`. `density` по умолчанию равна 1,
/// если в тексте нет файла сетки. Пустые строки и комментарии `#` пропускаются.
pub fn parse_input(text: &str) -> ProjectResult<FileInput> {
    parse_text(text, None)
}

fn parse_text(text: &str, directory: Option<&Path>) -> ProjectResult<FileInput> {
    let mut problem = TextProblem::default();
    for (index, raw) in text.lines().enumerate() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        problem.read_line(line, index + 1)?;
    }
    scale_problem(problem.into_data(directory)?)
}

/// Поля, собранные из текста постановки. Отсутствующие остаются `None`, пока
/// `into_data` не заполнит их из файла сетки или не сообщит о пропущенном ключе.
#[derive(Default)]
struct TextProblem {
    x: Option<Vec<f64>>,
    y: Option<Vec<f64>>,
    flexural: Option<f64>,
    nu: Option<f64>,
    density: Option<f64>,
    pillow: Option<[f64; 4]>,
    ks: Option<f64>,
    load: Option<[f64; 4]>,
    q: Option<f64>,
    grid: Option<String>,
}

impl TextProblem {
    fn read_line(&mut self, line: &str, line_no: usize) -> ProjectResult<()> {
        let (key, rest) = key_and_rest(line, line_no)?;
        match key {
            "grid" => set_once(&mut self.grid, grid_token(rest, line_no)?, "grid", line_no),
            "x" => set_once(&mut self.x, number_list(rest, "x", line_no)?, "x", line_no),
            "y" => set_once(&mut self.y, number_list(rest, "y", line_no)?, "y", line_no),
            "D" => set_once(
                &mut self.flexural,
                one_number(rest, "D", line_no)?,
                "D",
                line_no,
            ),
            "nu" => set_once(
                &mut self.nu,
                one_number(rest, "nu", line_no)?,
                "nu",
                line_no,
            ),
            "density" => set_once(
                &mut self.density,
                one_number(rest, "density", line_no)?,
                "density",
                line_no,
            ),
            "ks" => set_once(
                &mut self.ks,
                one_number(rest, "ks", line_no)?,
                "ks",
                line_no,
            ),
            "q" => set_once(&mut self.q, one_number(rest, "q", line_no)?, "q", line_no),
            "pillow" => set_once(
                &mut self.pillow,
                four_numbers(rest, "pillow", line_no)?,
                "pillow",
                line_no,
            ),
            "load" => set_once(
                &mut self.load,
                four_numbers(rest, "load", line_no)?,
                "load",
                line_no,
            ),
            other => Err(ProjectError::ParseInput(format!(
                "unknown key {other} on line {line_no}"
            ))),
        }
    }

    fn into_data(mut self, directory: Option<&Path>) -> ProjectResult<Data> {
        if let Some(path) = self.grid.take() {
            fill_from_mesh(&mut self, &grid_file(directory, &path))?;
        }
        let grid = Grid::new(&required(self.x, "x")?, &required(self.y, "y")?)?;
        Data::new(
            grid,
            ProblemParameters {
                bending: Bending {
                    flexural: required(self.flexural, "D")?,
                    nu: required(self.nu, "nu")?,
                },
                density: self.density.unwrap_or(1.0),
                pillow: required(self.pillow, "pillow")?,
                ks: required(self.ks, "ks")?,
                load: required(self.load, "load")?,
                q: required(self.q, "q")?,
            },
            |_, _| 0.0,
        )
    }
}

/// Геометрия берётся из INMOST, материал — из атрибута сетки.
/// В сетке нет подушки и нагрузки.
fn problem_from_mesh(path: &Path) -> ProjectResult<FileInput> {
    let mesh = read_mesh(path)?;
    let whole_plate = [0.0, mesh.grid.lx(), 0.0, mesh.grid.ly()];
    let data = Data::new(
        mesh.grid,
        ProblemParameters {
            bending: Bending {
                flexural: mesh.flexural,
                nu: mesh.nu,
            },
            density: mesh.density,
            pillow: whole_plate,
            ks: 0.0,
            load: whole_plate,
            q: 0.0,
        },
        |_, _| 0.0,
    )?;
    scale_problem(data)
}

fn fill_from_mesh(problem: &mut TextProblem, path: &Path) -> ProjectResult<()> {
    let mesh = read_mesh(path)?;
    problem.x = Some(use_mesh_lines(problem.x.take(), mesh.grid.x_lines(), "x")?);
    problem.y = Some(use_mesh_lines(problem.y.take(), mesh.grid.y_lines(), "y")?);
    problem.flexural = Some(use_mesh_value(problem.flexural.take(), mesh.flexural, "D")?);
    problem.nu = Some(use_mesh_value(problem.nu.take(), mesh.nu, "nu")?);
    problem.density = Some(use_mesh_value(
        problem.density.take(),
        mesh.density,
        "density",
    )?);
    Ok(())
}

struct MeshPlate {
    grid: Grid,
    flexural: f64,
    nu: f64,
    density: f64,
}

/// Линии читает `load_plate`. Числа `D`, `nu` и `density` по-прежнему приходят
/// из `r3_material`: интерфейс геометрии их не возвращает.
fn read_mesh(path: &Path) -> ProjectResult<MeshPlate> {
    let plate = super::load_plate(path)?;
    let material = super::pmf::load_tensor_mesh(path)?;
    if material.grid.x_lines() != plate.grid.x_lines()
        || material.grid.y_lines() != plate.grid.y_lines()
    {
        return Err(ProjectError::InvalidArgs(
            "геометрия INMOST не совпадает с материалом, прочитанным из файла сетки".into(),
        ));
    }
    Ok(MeshPlate {
        grid: plate.grid,
        flexural: material.flexural,
        nu: material.nu,
        density: material.density,
    })
}

/// Берётся значение из сетки. Значение, уже записанное в тексте, должно совпасть.
fn use_mesh_lines(written: Option<Vec<f64>>, mesh: &[f64], key: &str) -> ProjectResult<Vec<f64>> {
    match written {
        None => Ok(mesh.to_vec()),
        Some(written) if same_numbers(&written, mesh) => Ok(written),
        Some(_) => Err(ProjectError::ParseInput(format!(
            "{key} does not match the grid file"
        ))),
    }
}

fn use_mesh_value(written: Option<f64>, mesh: f64, key: &str) -> ProjectResult<f64> {
    match written {
        None => Ok(mesh),
        Some(written) if written == mesh => Ok(written),
        Some(_) => Err(ProjectError::ParseInput(format!(
            "{key} does not match the grid file"
        ))),
    }
}

fn same_numbers(written: &[f64], mesh: &[f64]) -> bool {
    written.len() == mesh.len() && written.iter().zip(mesh).all(|(left, right)| left == right)
}

fn scale_problem(data: Data) -> ProjectResult<FileInput> {
    let scales = scales_of(&data);
    let data = data.scale(scales.l0, scales.d0, scales.m0, scales.w0)?;
    Ok(FileInput { data, scales })
}

fn scales_of(data: &Data) -> Scales {
    Scales {
        l0: data.grid().lx().max(data.grid().ly()),
        d0: data.flexural(),
        m0: data.density(),
        w0: 1.0,
    }
}

/// Относительный путь сетки отсчитывается от `directory`, если текст пришёл из файла.
fn grid_file(directory: Option<&Path>, written: &str) -> PathBuf {
    let path = Path::new(written);
    if path.is_absolute() {
        return path.to_path_buf();
    }
    match directory {
        Some(directory) => directory.join(path),
        None => path.to_path_buf(),
    }
}

pub(super) fn format_input(input: &FileInput) -> String {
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

fn key_and_rest(line: &str, line_no: usize) -> ProjectResult<(&str, &str)> {
    let (key, rest) = line.split_once(char::is_whitespace).unwrap_or((line, ""));
    let key = key.trim_end_matches(':');
    if key.is_empty() {
        return Err(ProjectError::ParseInput(format!(
            "missing key on line {line_no}"
        )));
    }
    Ok((key, rest.trim()))
}

fn grid_token(rest: &str, line_no: usize) -> ProjectResult<String> {
    if rest.is_empty() {
        return Err(ProjectError::ParseInput(format!(
            "key grid on line {line_no} expects a path"
        )));
    }
    Ok(rest.to_string())
}

fn number_list(rest: &str, key: &str, line_no: usize) -> ProjectResult<Vec<f64>> {
    if rest.is_empty() {
        return Err(ProjectError::ParseInput(format!(
            "key {key} on line {line_no} expects a number"
        )));
    }
    rest.split_whitespace()
        .map(|token| {
            token.parse::<f64>().map_err(|_| {
                ProjectError::ParseInput(format!("cannot parse {token} on line {line_no}"))
            })
        })
        .collect()
}

fn one_number(rest: &str, key: &str, line_no: usize) -> ProjectResult<f64> {
    let values = number_list(rest, key, line_no)?;
    if values.len() != 1 {
        return Err(ProjectError::ParseInput(format!(
            "key {key} on line {line_no} expects one number"
        )));
    }
    Ok(values[0])
}

fn four_numbers(rest: &str, key: &str, line_no: usize) -> ProjectResult<[f64; 4]> {
    let values = number_list(rest, key, line_no)?;
    if values.len() != 4 {
        return Err(ProjectError::ParseInput(format!(
            "key {key} on line {line_no} expects four numbers"
        )));
    }
    Ok([values[0], values[1], values[2], values[3]])
}

fn set_once<T>(slot: &mut Option<T>, value: T, key: &str, line_no: usize) -> ProjectResult<()> {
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
        assert_eq!(input.data.eta(0.5, 0.25), 0.0);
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
        assert!(
            parse_input(&STAGE_ONE.replace("pillow 0.2 0.8 0.25 0.75", "pillow 0.1 0.8 0.25 0.75"))
                .is_err()
        );
    }

    #[test]
    fn file_roundtrip() {
        let input = parse_input(STAGE_ONE).unwrap();
        let path: PathBuf = std::env::temp_dir().join("plate-bending-io-test.txt");
        super::save_input(&path, &input).unwrap();
        let loaded = super::load_input(&path).unwrap();
        fs::remove_file(&path).unwrap();
        assert_eq!(loaded.data.nu(), input.data.nu());
        assert_eq!(loaded.data.pillow().x0(), input.data.pillow().x0());
    }

    #[test]
    fn both_grid_files_load_the_same_plate() {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("grids");
        let created = super::load_input(&root.join("tensor-3x3.pmf")).unwrap();
        let permuted = super::load_input(&root.join("tensor-3x3-permuted.pmf")).unwrap();
        assert_eq!(created.data.grid().x_lines(), &[0.0, 0.25, 0.625, 1.0][..]);
        assert_eq!(created.data.grid().y_lines(), &[0.0, 0.125, 0.5, 1.0][..]);
        assert!(created.data.grid().x_lines()[0].is_sign_positive());
        assert_eq!(
            permuted.data.grid().x_lines(),
            created.data.grid().x_lines()
        );
        assert_eq!(
            permuted.data.grid().y_lines(),
            created.data.grid().y_lines()
        );
        assert_eq!(created.data.flexural(), 1.0);
        assert_eq!(created.data.density(), 1.0);
        assert_eq!(created.data.nu(), 0.3);
        assert_eq!(created.data.ks(), 0.0);
        assert_eq!(created.data.q(), 0.0);
        assert_eq!(permuted.data.flexural(), created.data.flexural());
    }

    #[test]
    fn grid_path_supplies_geometry_and_keeps_the_load() {
        let mesh = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("grids/tensor-3x3.pmf");
        let text = format!(
            "\
grid {mesh}
pillow 0 0.25 0 0.125
ks 10
load 0.25 0.625 0.125 0.5
q 1
",
            mesh = mesh.display()
        );
        let input = parse_input(&text).unwrap();
        assert_eq!(input.data.grid().x_lines(), &[0.0, 0.25, 0.625, 1.0][..]);
        assert_eq!(input.data.flexural(), 1.0);
        assert_eq!(input.data.nu(), 0.3);
        assert_eq!(input.data.ks(), 10.0);
        assert_eq!(input.data.q(), 1.0);
        assert!(input.data.on_pillow(0, 0).unwrap());
        assert!(input.data.on_load(1, 1).unwrap());
        assert!(parse_input(&text.replace("q 1", "D 4\nq 1")).is_err());
    }
}
