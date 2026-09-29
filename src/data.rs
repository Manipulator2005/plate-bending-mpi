use crate::errors::ProjectError;
use crate::errors::ProjectResult;
use crate::grid::Grid;

/// Rectangle aligned with the grid lines. Edges are physical coordinates.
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

    pub fn grid(&self) -> &Grid {
        &self.grid
    }

    pub fn flexural(&self) -> f64 {
        self.flexural
    }

    pub fn nu(&self) -> f64 {
        self.nu
    }

    pub fn density(&self) -> f64 {
        self.density
    }

    pub fn pillow(&self) -> Patch {
        self.pillow
    }

    pub fn ks(&self) -> f64 {
        self.ks
    }

    pub fn load(&self) -> Patch {
        self.load
    }

    pub fn q(&self) -> f64 {
        self.q
    }

    pub fn on_pillow(&self, i: usize, j: usize) -> ProjectResult<bool> {
        element_inside(&self.grid, self.pillow, i, j)
    }

    pub fn on_load(&self, i: usize, j: usize) -> ProjectResult<bool> {
        element_inside(&self.grid, self.load, i, j)
    }
}

fn on_line(lines: &[f64], value: f64) -> bool {
    lines.iter().any(|line| *line == value)
}

fn element_inside(grid: &Grid, patch: Patch, i: usize, j: usize) -> ProjectResult<bool> {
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
}
