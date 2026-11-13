//! Static problem statement.
//!
//! The module stores the grid, flexural rigidity, Poisson ratio, density,
//! pillow and constant-load patch, and checks them on construction.

use crate::errors::ProjectError;
use crate::errors::ProjectResult;
use crate::grid::Grid;

/// Rectangle aligned with the grid lines.
#[derive(Debug, Clone, Copy)]
pub struct Patch {
    x0: f64,
    x1: f64,
    y0: f64,
    y1: f64,
}

impl Patch {
    pub fn x0(self) -> f64 {
        self.x0
    }

    pub fn x1(self) -> f64 {
        self.x1
    }

    pub fn y0(self) -> f64 {
        self.y0
    }

    pub fn y1(self) -> f64 {
        self.y1
    }

    fn aligned(grid: &Grid, x0: f64, x1: f64, y0: f64, y1: f64) -> ProjectResult<Self> {
        if ![x0, x1, y0, y1].iter().all(|value| value.is_finite()) {
            return Err(ProjectError::InvalidArgs(
                "patch edges must be finite".into(),
            ));
        }
        if x0 >= x1 || y0 >= y1 {
            return Err(ProjectError::InvalidArgs(
                "patch edges must satisfy x0 < x1 and y0 < y1".into(),
            ));
        }
        if !on_line(grid.x_lines(), x0)
            || !on_line(grid.x_lines(), x1)
            || !on_line(grid.y_lines(), y0)
            || !on_line(grid.y_lines(), y1)
        {
            return Err(ProjectError::InvalidArgs(
                "patch edges must lie on the grid lines".into(),
            ));
        }
        Ok(Self { x0, x1, y0, y1 })
    }
}

/// Static problem: grid, material, pillow and transverse load.
#[derive(Debug, Clone)]
pub struct Data {
    grid: Grid,
    /// Flexural rigidity \(D\).
    flexural: f64,
    nu: f64,
    /// Surface density \(\rho h\). Not used in the static solve.
    density: f64,
    pillow: Patch,
    ks: f64,
    load: Patch,
    q: f64,
}

impl Data {
    /// Data::new(grid, flexural, nu, density, pillow, ks, load, q) -> Result<Data, ProjectError>
    ///
    /// Checked static problem.
    ///
    /// # Arguments
    /// - `grid`: Tensor grid. Its lines start at zero and increase.
    /// - `flexural`: Flexural rigidity `D`. Must be positive.
    /// - `nu`: Poisson ratio. Must lie in `(-1, 1/2)`.
    /// - `density`: Surface density `rho h`. Must be positive.
    /// - `pillow`: Edges `x0 x1 y0 y1` of the pillow, on grid lines.
    /// - `ks`: Pillow coefficient. Must be finite and nonnegative.
    /// - `load`: Edges of the loaded patch, on grid lines.
    /// - `q`: Constant pressure. Must be finite.
    ///
    /// # Description
    /// The constructor rejects a material value outside its range and a
    /// patch that does not lie on the grid. The stored problem is the
    /// input of the static solve. Density is kept for the later dynamic
    /// stage and is not used by that solve.
    ///
    /// # Returns
    /// - `Data`: The checked problem.
    ///
    /// # Example
    /// ```
    /// use plate_bending::data::Data;
    /// use plate_bending::grid::Grid;
    ///
    /// let grid = Grid::new(&[0.0, 1.0], &[0.0, 1.0]).unwrap();
    /// let data = Data::new(grid, 1.0, 0.3, 1.0, [0.0, 1.0, 0.0, 1.0], 0.0, [0.0, 1.0, 0.0, 1.0], 1.0)
    ///     .unwrap();
    /// assert_eq!(data.q(), 1.0);
    /// ```
    pub fn new(
        grid: Grid,
        flexural: f64,
        nu: f64,
        density: f64,
        pillow: [f64; 4],
        ks: f64,
        load: [f64; 4],
        q: f64,
    ) -> ProjectResult<Self> {
        if !flexural.is_finite() || flexural <= 0.0 || !(-1.0 < nu && nu < 0.5) {
            return Err(ProjectError::InvalidArgs(
                "flexural rigidity must be positive and Poisson ratio must lie in (-1, 1/2)".into(),
            ));
        }
        if !density.is_finite() || density <= 0.0 {
            return Err(ProjectError::InvalidArgs(
                "surface density must be finite and positive".into(),
            ));
        }
        if !ks.is_finite() || ks < 0.0 {
            return Err(ProjectError::InvalidArgs(
                "pillow coefficient ks must be finite and nonnegative".into(),
            ));
        }
        if !q.is_finite() {
            return Err(ProjectError::Numerical(
                "load value q must be finite".into(),
            ));
        }
        let pillow = Patch::aligned(&grid, pillow[0], pillow[1], pillow[2], pillow[3])?;
        let load = Patch::aligned(&grid, load[0], load[1], load[2], load[3])?;
        Ok(Self {
            grid,
            flexural,
            nu,
            density,
            pillow,
            ks,
            load,
            q,
        })
    }

    /// First dimensionless experiment.
    pub fn stage_one() -> ProjectResult<Self> {
        let grid = Grid::new(&[0.0, 0.2, 0.5, 0.8, 1.0], &[0.0, 0.25, 0.5, 0.75, 1.0])?;
        Self::new(
            grid,
            1.0,
            0.3,
            1.0,
            [0.2, 0.8, 0.25, 0.75],
            10.0,
            [0.2, 0.5, 0.5, 0.75],
            1.0,
        )
    }

    /// Get grid from Data
    pub fn grid(&self) -> &Grid {
        &self.grid
    }

    /// Get flexural from Data
    pub fn flexural(&self) -> f64 {
        self.flexural
    }

    /// Get nu from Data
    pub fn nu(&self) -> f64 {
        self.nu
    }

    /// Get density from Data
    pub fn density(&self) -> f64 {
        self.density
    }

    /// Get pillow from Data
    pub fn pillow(&self) -> Patch {
        self.pillow
    }

    /// Get ks from Data
    pub fn ks(&self) -> f64 {
        self.ks
    }

    /// Get load from Data
    pub fn load(&self) -> Patch {
        self.load
    }

    /// Get q from Data
    pub fn q(&self) -> f64 {
        self.q
    }

    /// Check if the rectangle (i, j) is on the pillow patch.
    pub fn on_pillow(&self, i: usize, j: usize) -> ProjectResult<bool> {
        element_inside(&self.grid, self.pillow, i, j)
    }

    /// Check if the rectangle (i, j) is on the load patch.
    pub fn on_load(&self, i: usize, j: usize) -> ProjectResult<bool> {
        element_inside(&self.grid, self.load, i, j)
    }

    /// Replace the problem by its dimensionless form.
    ///
    /// Lengths are divided by \(L_0\), stiffness by \(D_0\), density by \(m_0\).
    /// The load scale is \(D_0 W_0/L_0^4\), the pillow scale is \(D_0/L_0^4\).
    /// Poisson's ratio is left unchanged.
    pub fn scale(&self, l0: f64, d0: f64, m0: f64, w0: f64) -> ProjectResult<Self> {
        if ![l0, d0, m0, w0]
            .iter()
            .all(|value| value.is_finite() && *value > 0.0)
        {
            return Err(ProjectError::InvalidArgs(
                "scales L0, D0, m0 and W0 must be finite and positive".into(),
            ));
        }
        let x = divide_by(self.grid.x_lines(), l0);
        let y = divide_by(self.grid.y_lines(), l0);
        let grid = Grid::new(&x, &y)?;
        let length4 = l0.powi(4);
        let q0 = d0 * w0 / length4;
        let k0 = d0 / length4;
        Self::new(
            grid,
            self.flexural / d0,
            self.nu,
            self.density / m0,
            divide_patch(self.pillow, l0),
            self.ks / k0,
            divide_patch(self.load, l0),
            self.q / q0,
        )
    }
}

/// Divide each value in `lines` by `scale`.
fn divide_by(lines: &[f64], scale: f64) -> Vec<f64> {
    lines.iter().map(|value| value / scale).collect()
}

/// Divide the edges of a patch by `scale`.
fn divide_patch(patch: Patch, scale: f64) -> [f64; 4] {
    [
        patch.x0 / scale,
        patch.x1 / scale,
        patch.y0 / scale,
        patch.y1 / scale,
    ]
}

/// Check if a value is on any of the lines.
fn on_line(lines: &[f64], value: f64) -> bool {
    lines.iter().any(|line| *line == value)
}

/// Check if an element is inside a patch.
pub fn element_inside(grid: &Grid, patch: Patch, i: usize, j: usize) -> ProjectResult<bool> {
    if i >= grid.n_x() || j >= grid.n_y() {
        return Err(ProjectError::OutOfBounds(format!(
            "rectangle ({i}, {j}) is outside the grid"
        )));
    }
    let x0 = grid.x_lines()[i];
    let x1 = grid.x_lines()[i + 1];
    let y0 = grid.y_lines()[j];
    let y1 = grid.y_lines()[j + 1];
    Ok(x0 >= patch.x0 && x1 <= patch.x1 && y0 >= patch.y0 && y1 <= patch.y1)
}

#[cfg(test)]
mod tests {
    use super::Data;
    use crate::grid::Grid;

    #[test]
    fn stage_one_patches_cover_the_expected_rectangles() {
        let data = Data::stage_one().expect("stage-one data");
        assert_eq!(data.flexural(), 1.0);
        assert_eq!(data.nu(), 0.3);
        assert_eq!(data.ks(), 10.0);
        assert_eq!(data.q(), 1.0);
        for i in 0..4 {
            for j in 0..4 {
                let pillow = (i == 1 || i == 2) && (j == 1 || j == 2);
                let load = i == 1 && j == 2;
                assert_eq!(data.on_pillow(i, j).unwrap(), pillow);
                assert_eq!(data.on_load(i, j).unwrap(), load);
            }
        }
    }

    #[test]
    fn patch_off_the_grid_lines_is_rejected() {
        let grid = Grid::new(&[0.0, 0.2, 0.5, 0.8, 1.0], &[0.0, 0.25, 0.5, 0.75, 1.0]).unwrap();
        let broken = Data::new(
            grid,
            1.0,
            0.3,
            1.0,
            [0.1, 0.8, 0.25, 0.75],
            10.0,
            [0.2, 0.5, 0.5, 0.75],
            1.0,
        );
        assert!(broken.is_err());
    }

    #[test]
    fn scale_uses_length_stiffness_density_and_deflection() {
        let grid = Grid::new(&[0.0, 2.0], &[0.0, 0.5]).unwrap();
        let data = Data::new(
            grid,
            4.0,
            0.3,
            3.0,
            [0.0, 2.0, 0.0, 0.5],
            8.0,
            [0.0, 2.0, 0.0, 0.5],
            1.0,
        )
        .unwrap();
        let scaled = data.scale(2.0, 4.0, 3.0, 1.0).unwrap();
        assert_eq!(scaled.grid().lx(), 1.0);
        assert_eq!(scaled.grid().ly(), 0.25);
        assert_eq!(scaled.flexural(), 1.0);
        assert_eq!(scaled.density(), 1.0);
        assert_eq!(scaled.nu(), 0.3);
        assert_eq!(scaled.q(), 4.0);
        assert_eq!(scaled.ks(), 32.0);
        assert_eq!(scaled.pillow().x1(), 1.0);
        assert_eq!(scaled.load().y1(), 0.25);
    }
}
