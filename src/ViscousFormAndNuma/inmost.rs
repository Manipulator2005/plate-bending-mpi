//! Тензорная пластина, прочитанная через общий интерфейс INMOST.
//!
//! Файлы `grids/tensor-3x3.pmf` и `grids/tensor-3x3-permuted.pmf` описывают одну сетку.
//! Расчётный номер берётся из координат узла: порядок в файле его не задаёт.
//! `Mesh` вызывают до циклов Rayon и после них, на потоке, создавшем `Context`.

use std::path::Path;

use course_inmost::{Geometry, Mesh};

use crate::errors::{ProjectError, ProjectResult};
use crate::grid::Grid;

/// Пластина в нумерации `Grid` и соответствие с номерами INMOST.
///
/// `node_of[k]` — номер узла `Geometry::xyz[k]`, `i + x_lines.len() * j`.
/// `element_of[c]` — номер прямоугольника ячейки `c`, `i + n_x * j`.
pub struct OrderedPlate {
    /// Линии и размеры пластины.
    pub grid: Grid,
    /// Номер в `grid` для каждого узла `Geometry::xyz`.
    pub node_of: Vec<usize>,
    /// Номер прямоугольника для каждой ячейки в порядке `offsets`.
    pub element_of: Vec<usize>,
}

/// Прочитать `.pmf` и восстановить тензорную пластину.
///
/// Ошибка INMOST возвращается как `ParseInput`. Путь не в Unicode — `InvalidArgs`.
pub fn load_plate(path: &Path) -> ProjectResult<OrderedPlate> {
    let mesh = Mesh::load(
        path.to_str()
            .ok_or_else(|| ProjectError::InvalidArgs("путь к сетке не в Unicode".into()))?,
    )
    .map_err(ProjectError::ParseInput)?;
    let geometry = mesh.geometry().map_err(ProjectError::ParseInput)?;
    plate_from_geometry(&geometry)
}

/// Собрать `Grid` из геометрии INMOST.
///
/// Сетка плоская, `z = 0`. Прямоугольники стоят сторонами вдоль осей и заполняют
/// все пары линий, без повторов и пропусков. `+0` и `-0` — одна линия; разные
/// ненулевые координаты не объединяются. Обход ячейки начинается с любого угла
/// и идёт в любую сторону.
pub fn plate_from_geometry(geometry: &Geometry) -> ProjectResult<OrderedPlate> {
    if geometry.dim != 2
        || geometry
            .xyz
            .iter()
            .flatten()
            .any(|value| !value.is_finite())
    {
        return Err(ProjectError::InvalidArgs(
            "требуется двумерная сетка с конечными координатами".into(),
        ));
    }

    if geometry.xyz.iter().any(|point| point[2] != 0.0) {
        return Err(ProjectError::InvalidArgs(
            "узлы пластины лежат в плоскости z = 0".into(),
        ));
    }

    let nodes: Vec<_> = geometry
        .xyz
        .iter()
        .map(|point| (point[0] + 0.0, point[1] + 0.0))
        .collect();

    let x_lines = coordinate_lines(nodes.iter().map(|node| node.0));
    let y_lines = coordinate_lines(nodes.iter().map(|node| node.1));
    let grid = Grid::new(&x_lines, &y_lines)?;
    if x_lines.len() * y_lines.len() != nodes.len() {
        return Err(ProjectError::InvalidArgs(
            "узлы не образуют все пары координатной сетки".into(),
        ));
    }

    let mut node_of = vec![0; nodes.len()];
    let mut seen = vec![false; nodes.len()];
    for (index, &(x, y)) in nodes.iter().enumerate() {
        let column = x_lines.iter().position(|line| *line == x).ok_or_else(|| {
            ProjectError::InvalidArgs("узел не лежит на координатной сетке".into())
        })?;
        let row = y_lines.iter().position(|line| *line == y).ok_or_else(|| {
            ProjectError::InvalidArgs("узел не лежит на координатной сетке".into())
        })?;
        let slot = column + x_lines.len() * row;
        if seen[slot] {
            return Err(ProjectError::InvalidArgs(
                "два узла имеют одинаковые координаты".into(),
            ));
        }
        seen[slot] = true;
        node_of[index] = slot;
    }

    let n_cells = grid.n_x() * grid.n_y();
    if geometry.offsets.len() != n_cells + 1
        || geometry.offsets.first() != Some(&0)
        || geometry.offsets.last() != Some(&geometry.nodes.len())
    {
        return Err(ProjectError::InvalidArgs(
            "число ячеек не совпадает с прямоугольниками сетки".into(),
        ));
    }

    let mut element_of = Vec::with_capacity(n_cells);
    let mut covered = vec![false; n_cells];
    for offsets in geometry.offsets.windows(2) {
        let corners: [usize; 4] = geometry
            .nodes
            .get(offsets[0]..offsets[1])
            .and_then(|cell| cell.try_into().ok())
            .ok_or_else(|| ProjectError::InvalidArgs("ячейка пластины — четырёхугольник".into()))?;
        if corners.iter().any(|&node| node >= nodes.len()) {
            return Err(ProjectError::OutOfBounds(
                "угол ячейки указывает за пределы списка узлов".into(),
            ));
        }
        if corners
            .iter()
            .enumerate()
            .any(|(i, node)| corners[..i].contains(node))
        {
            return Err(ProjectError::InvalidArgs("ячейка повторяет вершину".into()));
        }
        for edge in 0..4 {
            let (x1, y1) = nodes[corners[edge]];
            let (x2, y2) = nodes[corners[(edge + 1) % 4]];
            if (x1 != x2) == (y1 != y2) {
                return Err(ProjectError::InvalidArgs(
                    "обход ячейки идёт не по стороне прямоугольника".into(),
                ));
            }
        }
        let (column, row) = rectangle_at(&nodes, corners, &x_lines, &y_lines)?;
        let slot = column + grid.n_x() * row;
        if std::mem::replace(&mut covered[slot], true) {
            return Err(ProjectError::InvalidArgs(
                "один прямоугольник записан дважды".into(),
            ));
        }
        element_of.push(slot);
    }

    Ok(OrderedPlate {
        grid,
        node_of,
        element_of,
    })
}

/// Записать расчётную сетку в PMF.
///
/// Узлы идут в порядке `Grid::node`. Углы прямоугольника `(i, j)` перечисляются
/// против часовой стрелки от левого нижнего.
pub fn save_plate(grid: &Grid, path: &Path) -> ProjectResult<()> {
    let xyz: Vec<_> = grid
        .y_lines()
        .iter()
        .flat_map(|y| grid.x_lines().iter().map(move |x| [*x, *y, 0.0]))
        .collect();
    let mut nodes = Vec::new();
    let mut offsets = vec![0];
    for j in 0..grid.n_y() {
        for i in 0..grid.n_x() {
            nodes.push(grid.node(i, j)?);
            nodes.push(grid.node(i + 1, j)?);
            nodes.push(grid.node(i + 1, j + 1)?);
            nodes.push(grid.node(i, j + 1)?);
            offsets.push(nodes.len());
        }
    }
    let path = path
        .to_str()
        .ok_or_else(|| ProjectError::InvalidArgs("путь к сетке не в Unicode".into()))?;
    let mesh = Mesh::create(2, &xyz, &offsets, &nodes).map_err(ProjectError::ParseInput)?;
    mesh.save(path).map_err(ProjectError::ParseInput)
}

/// Различные значения по возрастанию. Сравнение точное, без допуска.
fn coordinate_lines(values: impl Iterator<Item = f64>) -> Vec<f64> {
    let mut lines = Vec::new();
    for value in values {
        if !lines.contains(&value) {
            lines.push(value);
        }
    }
    lines.sort_by(f64::total_cmp);
    lines
}

/// Индексы левой и нижней линий прямоугольника, заданного четырьмя углами.
fn rectangle_at(
    nodes: &[(f64, f64)],
    corners: [usize; 4],
    x_lines: &[f64],
    y_lines: &[f64],
) -> ProjectResult<(usize, usize)> {
    let mut xs = Vec::new();
    let mut ys = Vec::new();
    for node in corners {
        let (x, y) = nodes[node];
        if !xs.contains(&x) {
            xs.push(x);
        }
        if !ys.contains(&y) {
            ys.push(y);
        }
    }
    if xs.len() != 2 || ys.len() != 2 {
        return Err(ProjectError::InvalidArgs(
            "ячейка не является прямоугольником со сторонами вдоль осей".into(),
        ));
    }
    Ok((adjacent(&xs, x_lines)?, adjacent(&ys, y_lines)?))
}

/// Индекс левой из двух соседних линий. Линии через одну не принимаются.
fn adjacent(values: &[f64], lines: &[f64]) -> ProjectResult<usize> {
    let left = lines
        .iter()
        .position(|line| *line == values[0])
        .ok_or_else(|| ProjectError::InvalidArgs("узел не лежит на координатной линии".into()))?;
    let right = lines
        .iter()
        .position(|line| *line == values[1])
        .ok_or_else(|| ProjectError::InvalidArgs("узел не лежит на координатной линии".into()))?;
    let low = left.min(right);
    if left.max(right) != low + 1 {
        return Err(ProjectError::InvalidArgs(
            "прямоугольник перешагивает через координатную линию".into(),
        ));
    }
    Ok(low)
}

#[cfg(test)]
mod tests {
    use super::{load_plate, plate_from_geometry, save_plate};
    use crate::grid::Grid;
    use course_inmost::{Geometry, Mesh};
    use std::path::{Path, PathBuf};

    fn sample(name: &str) -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("grids")
            .join(name)
    }

    fn geometry(dim: i32, xyz: Vec<[f64; 3]>, offsets: Vec<usize>, nodes: Vec<usize>) -> Geometry {
        Geometry {
            dim,
            xyz,
            offsets,
            nodes,
        }
    }

    fn square() -> Geometry {
        geometry(
            2,
            vec![
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [1.0, 1.0, 0.0],
                [0.0, 1.0, 0.0],
            ],
            vec![0, 4],
            vec![0, 1, 2, 3],
        )
    }

    fn assert_permutation(map: &[usize], count: usize) {
        let mut seen = vec![false; count];
        assert_eq!(map.len(), count);
        for &index in map {
            assert!(index < count && !seen[index], "{map:?}");
            seen[index] = true;
        }
    }

    fn assert_same_plate(path: &Path) {
        let loaded = load_plate(path).unwrap();
        let mesh = Mesh::load(path.to_str().unwrap()).unwrap();
        let geometry = mesh.geometry().unwrap();
        let plate = plate_from_geometry(&geometry).unwrap();

        assert_eq!(loaded.grid.x_lines(), plate.grid.x_lines());
        assert_eq!(loaded.grid.y_lines(), plate.grid.y_lines());
        assert_eq!(loaded.node_of, plate.node_of);
        assert_eq!(loaded.element_of, plate.element_of);
        assert_eq!(plate.grid.x_lines(), &[0.0, 0.25, 0.625, 1.0]);
        assert_eq!(plate.grid.y_lines(), &[0.0, 0.125, 0.5, 1.0]);
        assert!(plate.grid.x_lines()[0].is_sign_positive());
        assert_eq!(plate.grid.n_nodes(), 16);
        assert_eq!(plate.grid.n_x() * plate.grid.n_y(), 9);
        assert_eq!(plate.grid.n_dofs(), 64);
        assert_permutation(&plate.node_of, 16);
        assert_permutation(&plate.element_of, 9);

        for cell in 0..plate.element_of.len() {
            let element = plate.element_of[cell];
            let i = element % plate.grid.n_x();
            let j = element / plate.grid.n_x();
            let mut corners: Vec<usize> = geometry.nodes
                [geometry.offsets[cell]..geometry.offsets[cell + 1]]
                .iter()
                .map(|&node| plate.node_of[node])
                .collect();
            let mut expected = vec![
                plate.grid.node(i, j).unwrap(),
                plate.grid.node(i + 1, j).unwrap(),
                plate.grid.node(i + 1, j + 1).unwrap(),
                plate.grid.node(i, j + 1).unwrap(),
            ];
            corners.sort_unstable();
            expected.sort_unstable();
            assert_eq!(corners, expected);
        }
    }

    #[test]
    fn both_grid_files_are_the_same_plate() {
        assert_same_plate(&sample("tensor-3x3.pmf"));
        assert_same_plate(&sample("tensor-3x3-permuted.pmf"));
    }

    #[test]
    fn square_maps_nodes_and_accepts_either_cycle() {
        let plate = plate_from_geometry(&square()).unwrap();
        assert_eq!(plate.grid.x_lines(), &[0.0, 1.0]);
        assert_eq!(plate.grid.y_lines(), &[0.0, 1.0]);
        assert_eq!(plate.node_of, vec![0, 1, 3, 2]);
        assert_eq!(plate.element_of, vec![0]);

        let clockwise = geometry(2, square().xyz, vec![0, 4], vec![0, 3, 2, 1]);
        let shifted = geometry(2, square().xyz, vec![0, 4], vec![1, 2, 3, 0]);
        assert_eq!(plate_from_geometry(&clockwise).unwrap().element_of, vec![0]);
        assert_eq!(plate_from_geometry(&shifted).unwrap().element_of, vec![0]);
        assert_eq!(
            plate_from_geometry(&clockwise).unwrap().node_of,
            plate.node_of
        );
    }

    #[test]
    fn signed_zero_is_one_positive_line() {
        let mut data = square();
        data.xyz[0][0] = -0.0;
        let plate = plate_from_geometry(&data).unwrap();
        assert!(plate.grid.x_lines()[0].is_sign_positive());
        assert_eq!(plate.grid.x_lines(), &[0.0, 1.0]);
        assert_eq!(plate.node_of, vec![0, 1, 3, 2]);
    }

    #[test]
    fn stage_one_grid_round_trip() {
        let grid = Grid::new(&[0.0, 0.2, 0.5, 0.8, 1.0], &[0.0, 0.25, 0.5, 0.75, 1.0]).unwrap();
        let dir = std::env::temp_dir().join(format!("plate-inmost-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("stage-one.pmf");
        save_plate(&grid, &path).unwrap();
        let plate = load_plate(&path).unwrap();
        assert_eq!(plate.grid.x_lines(), grid.x_lines());
        assert_eq!(plate.grid.y_lines(), grid.y_lines());
        assert_eq!(plate.grid.n_nodes(), 25);
        assert_eq!(plate.grid.n_dofs(), 100);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn backtracking_along_two_sides_is_not_a_rectangle() {
        let mut cell = square();
        cell.nodes = vec![0, 1, 2, 1];
        assert!(plate_from_geometry(&cell).is_err());
    }

    #[test]
    fn bad_geometry_is_rejected() {
        let mut diagonal = square();
        diagonal.nodes = vec![0, 2, 1, 3];
        let triangle = geometry(
            2,
            vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            vec![0, 3],
            vec![0, 1, 2],
        );
        let mut duplicate = square();
        duplicate.xyz.push([0.0, 0.0, 0.0]);
        let repeated = geometry(2, square().xyz, vec![0, 4, 8], vec![0, 1, 2, 3, 0, 1, 2, 3]);
        let gap = geometry(
            2,
            vec![
                [0.0, 0.0, 0.0],
                [0.5, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.5, 1.0, 0.0],
                [1.0, 1.0, 0.0],
            ],
            vec![0, 4],
            vec![0, 1, 4, 3],
        );
        let span = geometry(2, gap.xyz.clone(), vec![0, 4], vec![0, 2, 5, 3]);
        let mut lifted = square();
        lifted.xyz[2][2] = 1.0;
        let volume = geometry(3, square().xyz, square().offsets, square().nodes);
        let mut missing = square();
        missing.xyz[1][0] = f64::NAN;

        for data in [
            diagonal, triangle, duplicate, repeated, gap, span, lifted, volume, missing,
        ] {
            assert!(plate_from_geometry(&data).is_err());
        }
    }
}
