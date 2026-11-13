//! Тензорная пластина, прочитанная из сетки INMOST `.pmf`.
//!
//! Образцы в `grids/` хранят одну плоскую четырёхугольную сетку дважды: в порядке
//! создания и с переставленными номерами узлов, порядком ячеек и знаковым нулём.
//! Координатные линии восстанавливаются по координатам узлов. Номера в файле
//! не задают положение.

use std::fs;
use std::path::Path;

use crate::errors::{ProjectError, ProjectResult};
use crate::grid::Grid;

const NODE_KIND: u8 = 2;
const CELL_KIND: u8 = 5;
/// Шесть счётчиков little-endian: узлы, неиспользуемое слово, рёбра, ячейки, неиспользуемое слово, углы.
const HEADER_AT: usize = 0x1f;
const HEADER_WORDS: usize = 6;
const PAIR_BYTES: usize = 16;
const CELL_RECORD_BYTES: usize = 40;
const CORNERS: usize = 4;

/// Пластина, восстановленная из файла `.pmf`.
///
/// `flexural`, `density` и `nu` — общий атрибут ячейки `r3_material`
/// в порядке \([D, \rho h, \nu]\).
#[derive(Debug, Clone)]
pub(super) struct TensorMesh {
    pub grid: Grid,
    pub flexural: f64,
    pub density: f64,
    pub nu: f64,
}

/// Прочитать `path` и восстановить тензорную пластину, которую описывает эта сетка.
pub(super) fn load_tensor_mesh(path: &Path) -> ProjectResult<TensorMesh> {
    parse_tensor_mesh(&fs::read(path)?)
}

fn parse_tensor_mesh(bytes: &[u8]) -> ProjectResult<TensorMesh> {
    let nodes = node_coordinates(bytes)?;
    let (x_lines, y_lines) = tensor_lines(&nodes)?;
    let grid = Grid::new(&x_lines, &y_lines)?;
    check_header(bytes, &grid)?;
    check_cells(bytes, &nodes, &x_lines, &y_lines)?;
    let [flexural, density, nu] = material(bytes, grid.n_x() * grid.n_y())?;
    Ok(TensorMesh {
        grid,
        flexural,
        density,
        nu,
    })
}

/// Байт типа узла встречается и внутри посторонних чисел.
/// Оставляется тот блок, чьи пары конечны и образуют полную тензорную сетку.
fn node_coordinates(bytes: &[u8]) -> ProjectResult<Vec<(f64, f64)>> {
    let mut found = None;
    for (count, payload) in sections(bytes, NODE_KIND) {
        let Some(nodes) = finite_nodes(bytes, count, payload) else {
            continue;
        };
        if tensor_lines(&nodes).is_err() {
            continue;
        }
        if found.is_some() {
            return Err(ProjectError::ParseInput(
                "pmf file contains two node coordinate sections".into(),
            ));
        }
        found = Some(nodes);
    }
    found.ok_or_else(|| ProjectError::ParseInput("node coordinate block is missing".into()))
}

fn finite_nodes(bytes: &[u8], count: u32, payload: usize) -> Option<Vec<(f64, f64)>> {
    let count = count as usize;
    if !block_fits(bytes.len(), payload, count, PAIR_BYTES) {
        return None;
    }
    let mut nodes = Vec::with_capacity(count);
    for index in 0..count {
        let offset = payload + index * PAIR_BYTES;
        let x = read_f64(bytes, offset);
        let y = read_f64(bytes, offset + 8);
        if !x.is_finite() || !y.is_finite() {
            return None;
        }
        nodes.push((positive_zero(x), positive_zero(y)));
    }
    Some(nodes)
}

/// `+0` и `-0` — одна координатная линия.
fn positive_zero(value: f64) -> f64 {
    if value == 0.0 { 0.0 } else { value }
}

fn tensor_lines(nodes: &[(f64, f64)]) -> ProjectResult<(Vec<f64>, Vec<f64>)> {
    if nodes.len() < 4 {
        return Err(ProjectError::InvalidArgs(
            "a tensor plate needs at least four nodes".into(),
        ));
    }
    let x_lines = unique_sorted(nodes.iter().map(|(x, _)| *x));
    let y_lines = unique_sorted(nodes.iter().map(|(_, y)| *y));
    if x_lines.len() * y_lines.len() != nodes.len() {
        return Err(ProjectError::InvalidArgs(
            "nodes are not the full product of the coordinate lines".into(),
        ));
    }
    let mut seen = vec![false; nodes.len()];
    for &(x, y) in nodes {
        let i = line_index(&x_lines, x)?;
        let j = line_index(&y_lines, y)?;
        let slot = i + x_lines.len() * j;
        if seen[slot] {
            return Err(ProjectError::InvalidArgs(
                "two nodes share the same coordinates".into(),
            ));
        }
        seen[slot] = true;
    }
    Ok((x_lines, y_lines))
}

fn check_header(bytes: &[u8], grid: &Grid) -> ProjectResult<()> {
    if bytes.len() < HEADER_AT + HEADER_WORDS * 4 {
        return Err(ProjectError::ParseInput("pmf header is truncated".into()));
    }
    let nodes = read_u32(bytes, HEADER_AT)?;
    let edges = read_u32(bytes, HEADER_AT + 8)?;
    let cells = read_u32(bytes, HEADER_AT + 12)?;
    let corners = read_u32(bytes, HEADER_AT + 20)?;
    let expect_nodes = grid.n_nodes() as u32;
    let expect_cells = (grid.n_x() * grid.n_y()) as u32;
    let expect_edges =
        (grid.y_lines().len() * grid.n_x() + grid.x_lines().len() * grid.n_y()) as u32;
    if nodes != expect_nodes
        || edges != expect_edges
        || cells != expect_cells
        || corners != CORNERS as u32
    {
        return Err(ProjectError::InvalidArgs(
            "pmf header counts do not match the tensor geometry".into(),
        ));
    }
    Ok(())
}

fn check_cells(
    bytes: &[u8],
    nodes: &[(f64, f64)],
    x_lines: &[f64],
    y_lines: &[f64],
) -> ProjectResult<()> {
    let n_cells = (x_lines.len() - 1) * (y_lines.len() - 1);
    let (_count, payload) = find_section(bytes, CELL_KIND, Some(n_cells as u32))?;
    let corners = read_u32(bytes, payload)? as usize;
    if corners != CORNERS {
        return Err(ProjectError::InvalidArgs(
            "plate cells must be quadrilaterals".into(),
        ));
    }
    // A table of `corners + 1` integers sits between the corner count and the quad records.
    let records_at = payload + 4 + (corners + 1) * 4;
    if !block_fits(bytes.len(), records_at, n_cells, CELL_RECORD_BYTES) {
        return Err(ProjectError::ParseInput("cell block is truncated".into()));
    }

    let mut covered = vec![false; n_cells];
    for cell in 0..n_cells {
        let corners = cell_corners(bytes, records_at + cell * CELL_RECORD_BYTES, nodes.len())?;
        let (i, j) = rectangle(nodes, corners, x_lines, y_lines)?;
        let slot = i + (x_lines.len() - 1) * j;
        if covered[slot] {
            return Err(ProjectError::InvalidArgs(
                "the same rectangle is stored more than once".into(),
            ));
        }
        covered[slot] = true;
    }
    Ok(())
}

fn cell_corners(bytes: &[u8], offset: usize, n_nodes: usize) -> ProjectResult<[usize; 4]> {
    let mut corners = [0; CORNERS];
    for corner in 0..CORNERS {
        let node = read_u32(bytes, offset + 4 * corner)? as usize;
        if node >= n_nodes {
            return Err(ProjectError::OutOfBounds(
                "cell corner points outside the node list".into(),
            ));
        }
        corners[corner] = node;
    }
    Ok(corners)
}

fn rectangle(
    nodes: &[(f64, f64)],
    corners: [usize; 4],
    x_lines: &[f64],
    y_lines: &[f64],
) -> ProjectResult<(usize, usize)> {
    if repeated_corner(corners) {
        return Err(ProjectError::InvalidArgs(
            "a cell repeats one of its corners".into(),
        ));
    }
    let (xs, ys) = distinct_axes(nodes, corners);
    if xs.len() != 2 || ys.len() != 2 {
        return Err(ProjectError::InvalidArgs(
            "a cell is not an axis-aligned rectangle".into(),
        ));
    }
    Ok((adjacent_lines(&xs, x_lines)?, adjacent_lines(&ys, y_lines)?))
}

fn repeated_corner(corners: [usize; 4]) -> bool {
    corners
        .iter()
        .enumerate()
        .any(|(index, node)| corners[..index].contains(node))
}

fn distinct_axes(nodes: &[(f64, f64)], corners: [usize; 4]) -> (Vec<f64>, Vec<f64>) {
    let mut xs = Vec::new();
    let mut ys = Vec::new();
    for node in corners {
        let (x, y) = nodes[node];
        push_new(&mut xs, x);
        push_new(&mut ys, y);
    }
    (xs, ys)
}

fn push_new(values: &mut Vec<f64>, value: f64) {
    if !values.iter().any(|stored| *stored == value) {
        values.push(value);
    }
}

fn adjacent_lines(values: &[f64], lines: &[f64]) -> ProjectResult<usize> {
    let left = line_index(lines, values[0])?;
    let right = line_index(lines, values[1])?;
    let low = left.min(right);
    if left.max(right) != low + 1 {
        return Err(ProjectError::InvalidArgs(
            "a cell skips a coordinate line".into(),
        ));
    }
    Ok(low)
}

/// `r3_material` — одна тройка \([D, \rho h, \nu]\) на ячейку, затем хвостовой счётчик ячеек.
fn material(bytes: &[u8], n_cells: usize) -> ProjectResult<[f64; 3]> {
    let values = n_cells
        .checked_mul(3)
        .ok_or_else(|| ProjectError::ParseInput("material block is too large".into()))?;
    let block = values * 8;
    if bytes.len() < block + 1 || bytes[bytes.len() - 1] != n_cells as u8 {
        return Err(ProjectError::ParseInput(
            "material block does not close the pmf file".into(),
        ));
    }
    let start = bytes.len() - 1 - block;
    let first = read_triple(bytes, start)?;
    for cell in 1..n_cells {
        let triple = read_triple(bytes, start + cell * 24)?;
        if triple != first {
            return Err(ProjectError::InvalidArgs(
                "r3_material must be the same in every cell".into(),
            ));
        }
    }
    let [flexural, density, nu] = first;
    if flexural <= 0.0 || density <= 0.0 || !(-1.0 < nu && nu < 0.5) {
        return Err(ProjectError::InvalidArgs(
            "r3_material must have positive D and density and Poisson ratio in (-1, 1/2)".into(),
        ));
    }
    Ok(first)
}

fn read_triple(bytes: &[u8], offset: usize) -> ProjectResult<[f64; 3]> {
    let triple = [
        read_f64(bytes, offset),
        read_f64(bytes, offset + 8),
        read_f64(bytes, offset + 16),
    ];
    if triple.iter().any(|value| !value.is_finite()) {
        return Err(ProjectError::ParseInput(
            "r3_material components must be finite".into(),
        ));
    }
    Ok(triple)
}

/// Каждый байт, равный `kind`, за которым идёт правдоподобный счётчик.
/// Несколько совпадений — случайности внутри других чисел; вызывающий оставляет подходящий блок.
fn sections(bytes: &[u8], kind: u8) -> Vec<(u32, usize)> {
    let mut found = Vec::new();
    if bytes.len() < 5 {
        return found;
    }
    for offset in 0..=bytes.len() - 5 {
        if bytes[offset] != kind {
            continue;
        }
        let Ok(count) = read_u32(bytes, offset + 1) else {
            continue;
        };
        if count == 0 || count > 1_000_000 {
            continue;
        }
        found.push((count, offset + 5));
    }
    found
}

fn find_section(bytes: &[u8], kind: u8, expected: Option<u32>) -> ProjectResult<(u32, usize)> {
    let mut found = None;
    for section in sections(bytes, kind) {
        if expected.is_some_and(|want| want != section.0) {
            continue;
        }
        if found.is_some() {
            return Err(ProjectError::ParseInput(
                "pmf file contains two sections of the same kind".into(),
            ));
        }
        found = Some(section);
    }
    found.ok_or_else(|| ProjectError::ParseInput("pmf section is missing".into()))
}

fn block_fits(file_len: usize, start: usize, count: usize, stride: usize) -> bool {
    count
        .checked_mul(stride)
        .and_then(|span| start.checked_add(span))
        .is_some_and(|end| end <= file_len)
}

fn read_u32(bytes: &[u8], offset: usize) -> ProjectResult<u32> {
    let chunk = bytes
        .get(offset..offset + 4)
        .ok_or_else(|| ProjectError::ParseInput("pmf file is truncated".into()))?;
    Ok(u32::from_le_bytes(chunk.try_into().unwrap()))
}

fn read_f64(bytes: &[u8], offset: usize) -> f64 {
    f64::from_le_bytes(bytes[offset..offset + 8].try_into().unwrap())
}

fn unique_sorted(values: impl Iterator<Item = f64>) -> Vec<f64> {
    let mut lines = Vec::new();
    for value in values {
        push_new(&mut lines, value);
    }
    lines.sort_by(f64::total_cmp);
    lines
}

fn line_index(lines: &[f64], value: f64) -> ProjectResult<usize> {
    lines
        .iter()
        .position(|line| *line == value)
        .ok_or_else(|| ProjectError::InvalidArgs("node is not on a coordinate line".into()))
}

#[cfg(test)]
mod tests {
    use super::load_tensor_mesh;
    use std::path::PathBuf;

    fn sample(name: &str) -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("grids")
            .join(name)
    }

    #[test]
    fn both_grid_files_are_the_same_plate() {
        let plain = load_tensor_mesh(&sample("tensor-3x3.pmf")).unwrap();
        let permuted = load_tensor_mesh(&sample("tensor-3x3-permuted.pmf")).unwrap();
        assert_eq!(plain.grid.x_lines(), &[0.0, 0.25, 0.625, 1.0]);
        assert_eq!(plain.grid.y_lines(), &[0.0, 0.125, 0.5, 1.0]);
        assert_eq!(plain.grid.x_lines(), permuted.grid.x_lines());
        assert_eq!(plain.grid.y_lines(), permuted.grid.y_lines());
        assert_eq!(plain.grid.n_nodes(), 16);
        assert_eq!(plain.grid.n_x() * plain.grid.n_y(), 9);
        assert_eq!(plain.grid.n_dofs(), 64);
        assert_eq!(plain.flexural, 1.0);
        assert_eq!(plain.density, 1.0);
        assert_eq!(plain.nu, 0.3);
        assert_eq!(plain.flexural, permuted.flexural);
        assert_eq!(plain.density, permuted.density);
        assert_eq!(plain.nu, permuted.nu);
        assert!(plain.grid.x_lines()[0].is_sign_positive());
    }
}
