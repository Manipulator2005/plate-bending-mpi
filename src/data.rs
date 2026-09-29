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

fn on_line(lines: &[f64], value: f64) -> bool {
    lines.iter().any(|line| *line == value)
}
