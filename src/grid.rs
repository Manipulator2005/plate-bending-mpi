//! Прямоугольная тензорная сетка.
//!
//! Модуль хранит возрастающие линии `x` и `y` и сообщает размеры элементов,
//! число узлов и глобальные номера четырёх степеней свободы.

use crate::errors::ProjectError;
use crate::errors::ProjectResult;

/// Прямоугольная тензорная сетка. Линии начинаются в нуле и строго возрастают.
#[derive(Debug, Clone)]
pub struct Grid {
    x: Vec<f64>,
    y: Vec<f64>,
}

impl Grid {
    pub fn new(x: &[f64], y: &[f64]) -> ProjectResult<Self> {
        check_lines(x, "x")?;
        check_lines(y, "y")?;
        Ok(Grid {
            x: x.to_vec(),
            y: y.to_vec(),
        })
    }

    /// Число прямоугольников вдоль оси x.
    pub fn n_x(&self) -> usize {
        self.x.len() - 1
    }

    /// Число прямоугольников вдоль оси y.
    pub fn n_y(&self) -> usize {
        self.y.len() - 1
    }

    /// Общее число узлов.
    pub fn n_nodes(&self) -> usize {
        self.x.len() * self.y.len()
    }

    /// Число неизвестных в системе
    /// (`w`, `w_x`, `w_y`, `w_xy` в каждом узле).
    pub fn n_dofs(&self) -> usize {
        4 * self.n_nodes()
    }

    /// Число `f64` в одном узловом столбце: 4 компоненты × линии `y`.
    pub fn column_dofs(&self) -> usize {
        4 * self.y_lines().len()
    }

    /// То же, что \(L_x\): длина сетки вдоль x.
    pub fn lx(&self) -> f64 {
        self.x[self.x.len() - 1]
    }

    /// То же, что \(L_y\): длина сетки вдоль y.
    pub fn ly(&self) -> f64 {
        self.y[self.y.len() - 1]
    }

    /// Линии сетки по x.
    pub fn x_lines(&self) -> &[f64] {
        &self.x
    }

    /// Линии сетки по y.
    pub fn y_lines(&self) -> &[f64] {
        &self.y
    }

    /// Ширина прямоугольника `i` вдоль x.
    pub fn h_xi(&self, i: usize) -> ProjectResult<f64> {
        if i >= self.n_x() {
            return Err(ProjectError::OutOfBounds(format!(
                "x-rectangle {i} is outside 0..{}",
                self.n_x()
            )));
        }
        Ok(self.x[i + 1] - self.x[i])
    }

    /// Высота прямоугольника `j` вдоль y.
    pub fn h_yi(&self, j: usize) -> ProjectResult<f64> {
        if j >= self.n_y() {
            return Err(ProjectError::OutOfBounds(format!(
                "y-rectangle {j} is outside 0..{}",
                self.n_y()
            )));
        }
        Ok(self.y[j + 1] - self.y[j])
    }

    /// Плоский номер узла в точке сетки `(i, j)`.
    /// Example: | 6 7 8 | <_ 2  
    ///          | 3 4 5 | <- 1
    ///          | 0 1 2 | <- 0
    ///            ^ ^ ^
    ///            | | |
    ///            0 1 2
    pub fn node(&self, i: usize, j: usize) -> ProjectResult<usize> {
        if i >= self.x.len() || j >= self.y.len() {
            return Err(ProjectError::OutOfBounds(format!(
                "node ({i}, {j}) is outside the grid"
            )));
        }
        Ok(i + self.x.len() * j)
    }

    /// Глобальные номера \(w, w_x, w_y, w_{xy}\) в узле `(i, j)`.
    pub fn node_dofs(&self, i: usize, j: usize) -> ProjectResult<[usize; 4]> {
        let base = 4 * self.node(i, j)?;
        Ok([base, base + 1, base + 2, base + 3])
    }

    /// Шестнадцать глобальных номеров прямоугольника `(i, j)`.
    ///
    /// Углы обходятся против часовой стрелки от левого нижнего. Внутри угла
    /// порядок \(w, w_x, w_y, w_{xy}\).
    pub fn element_dofs(&self, i: usize, j: usize) -> ProjectResult<[usize; 16]> {
        if i >= self.n_x() || j >= self.n_y() {
            return Err(ProjectError::OutOfBounds(format!(
                "rectangle ({i}, {j}) is outside the grid"
            )));
        }
        let corners = [(i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)];
        let mut dofs = [0; 16];
        for (k, (ci, cj)) in corners.into_iter().enumerate() {
            let base = 4 * self.node(ci, cj)?;
            dofs[4 * k] = base;
            dofs[4 * k + 1] = base + 1;
            dofs[4 * k + 2] = base + 2;
            dofs[4 * k + 3] = base + 3;
        }
        Ok(dofs)
    }

    /// Узлы сетки как пары `(i, j)`.
    pub fn nodes(&self) -> impl Iterator<Item = (usize, usize)> + '_ {
        let n_x = self.x.len();
        (0..self.y.len()).flat_map(move |j| (0..n_x).map(move |i| (i, j)))
    }
}

/// Проверить линии: не меньше двух, конечные, начинаются в нуле, строго возрастают.
fn check_lines(line: &[f64], axis: &str) -> ProjectResult<()> {
    if line.len() < 2 {
        return Err(ProjectError::InvalidArgs(format!(
            "grid axis {axis} needs at least two lines"
        )));
    }
    if line.iter().any(|value| !value.is_finite()) {
        return Err(ProjectError::InvalidArgs(format!(
            "grid axis {axis} must contain finite coordinates"
        )));
    }
    if line[0] != 0.0 {
        return Err(ProjectError::InvalidArgs(format!(
            "grid axis {axis} must start at 0"
        )));
    }
    if line.windows(2).any(|pair| pair[1] <= pair[0]) {
        return Err(ProjectError::InvalidArgs(format!(
            "grid axis {axis} must be strictly increasing"
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::Grid;

    fn stage_one() -> Grid {
        Grid::new(&[0.0, 0.2, 0.5, 0.8, 1.0], &[0.0, 0.25, 0.5, 0.75, 1.0])
            .expect("stage-one lines")
    }

    #[test]
    fn stage_one_grid_has_the_expected_numbering() {
        let grid = stage_one();
        assert_eq!(grid.n_x(), 4);
        assert_eq!(grid.n_y(), 4);
        assert_eq!(grid.n_nodes(), 25);
        assert_eq!(grid.n_dofs(), 100);
        assert_eq!(grid.lx(), 1.0);
        assert_eq!(grid.ly(), 1.0);
        assert_eq!(grid.h_xi(0).unwrap(), 0.2);
        assert_eq!(grid.h_yi(0).unwrap(), 0.25);
        assert_eq!(
            grid.element_dofs(0, 0).unwrap(),
            [0, 1, 2, 3, 4, 5, 6, 7, 24, 25, 26, 27, 20, 21, 22, 23]
        );
    }

    #[test]
    fn bad_lines_and_indices_are_rejected() {
        assert!(Grid::new(&[0.0], &[0.0, 1.0]).is_err());
        assert!(Grid::new(&[0.0, 1.0, 0.5], &[0.0, 1.0]).is_err());
        assert!(Grid::new(&[0.2, 1.0], &[0.0, 1.0]).is_err());
        let grid = stage_one();
        assert!(grid.h_xi(4).is_err());
        assert!(grid.node(5, 0).is_err());
        assert!(grid.element_dofs(4, 0).is_err());
    }
}
