//! Rectangular tensor grid.
//!
//! The module stores increasing `x` and `y` lines and reports element sizes,
//! the node count and the global numbers of the four degrees of freedom.

use crate::errors::ProjectError;
use crate::errors::ProjectResult;

/// Rectangular tensor grid. Lines start at 0 and increase strictly.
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

    /// number of rectangles on x axis
    pub fn n_x(&self) -> usize {
        self.x.len() - 1
    }

    /// number of rectangles on y axis
    pub fn n_y(&self) -> usize {
        self.y.len() - 1
    }

    /// total number of nodes
    pub fn n_nodes(&self) -> usize {
        self.x.len() * self.y.len()
    }

    /// number of unknown elements in the system
    /// (w, w_x, w_y, w_xy in each node)
    pub fn n_dofs(&self) -> usize {
        4 * self.n_nodes()
    }

    /// the same as L_x (length of the grid along x)
    pub fn lx(&self) -> f64 {
        self.x[self.x.len() - 1]
    }

    /// the same as L_y (length of the grid along y)
    pub fn ly(&self) -> f64 {
        self.y[self.y.len() - 1]
    }

    /// Get x lines from Grid
    pub fn x_lines(&self) -> &[f64] {
        &self.x
    }

    /// Get y lines from Grid
    pub fn y_lines(&self) -> &[f64] {
        &self.y
    }

    /// Width of rectangle `i` along x.
    pub fn h_xi(&self, i: usize) -> ProjectResult<f64> {
        if i >= self.n_x() {
            return Err(ProjectError::OutOfBounds(format!(
                "x-rectangle {i} is outside 0..{}",
                self.n_x()
            )));
        }
        Ok(self.x[i + 1] - self.x[i])
    }

    /// Height of rectangle `j` along y.
    pub fn h_yi(&self, j: usize) -> ProjectResult<f64> {
        if j >= self.n_y() {
            return Err(ProjectError::OutOfBounds(format!(
                "y-rectangle {j} is outside 0..{}",
                self.n_y()
            )));
        }
        Ok(self.y[j + 1] - self.y[j])
    }

    /// Flat node number of grid point `(i, j)`.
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

    /// Global indices of \(w, w_x, w_y, w_{xy}\) at node `(i, j)`.
    pub fn node_dofs(&self, i: usize, j: usize) -> ProjectResult<[usize; 4]> {
        let base = 4 * self.node(i, j)?;
        Ok([base, base + 1, base + 2, base + 3])
    }

    /// Sixteen global indices of rectangle `(i, j)`.
    ///
    /// Corners run counter-clockwise from the lower left. Inside each corner
    /// the order is \(w, w_x, w_y, w_{xy}\).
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
}

/// Check if the lines are valid: at least two, finite, start at 0, strictly increasing.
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
