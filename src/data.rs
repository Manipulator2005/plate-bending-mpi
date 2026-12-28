//! Постановка статической задачи.
//!
//! Модуль хранит сетку, изгибную жёсткость, коэффициент Пуассона, плотность,
//! вязкость, подушку и площадку постоянной нагрузки и проверяет их при построении.

use std::fmt;
use std::sync::Arc;

use crate::errors::ProjectError;
use crate::errors::ProjectResult;
use crate::grid::Grid;

/// Изгибная жёсткость `D` и коэффициент Пуассона.
// Структура заводилась, чтобы удобнее передавать аргументы в функции.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Bending {
    pub flexural: f64,
    pub nu: f64,
}

impl Bending {
    /// Отвергнуть неконечную или неположительную `D` и `ν` вне `(-1, 1/2)`.
    pub fn check(self) -> ProjectResult<()> {
        if !self.flexural.is_finite() || self.flexural <= 0.0 || !(-1.0 < self.nu && self.nu < 0.5)
        {
            return Err(ProjectError::InvalidArgs(
                "изгибная жёсткость D должна быть конечной и положительной, а коэффициент Пуассона лежать в (-1, 1/2)".into(),
            ));
        }
        Ok(())
    }
}

/// Прямоугольник, края которого лежат на линиях сетки.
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

/// Числа постановки: материал, подушка и нагрузка.
///
/// Площадки заданы краями `x0 x1 y0 y1`, а не [`Patch`]: `Patch` создаётся
/// только в [`Data::new`] после проверки краёв по линиям сетки.
// Структура заводилась, чтобы удобнее передавать аргументы в функции.
#[derive(Clone, Copy, Debug)]
pub struct ProblemParameters {
    pub bending: Bending,
    pub density: f64,
    pub pillow: [f64; 4],
    pub ks: f64,
    pub load: [f64; 4],
    pub q: f64,
}

/// Статическая задача: сетка, материал, подушка и поперечная нагрузка.
#[derive(Clone)]
pub struct Data {
    grid: Grid,
    /// Изгибная жёсткость \(D\) и коэффициент Пуассона.
    bending: Bending,
    /// Поверхностная плотность \(\rho h\). В статическом решении не используется.
    density: f64,
    pillow: Patch,
    ks: f64,
    load: Patch,
    q: f64,
    /// Вязкость изгиба \(\eta(x,y)\ge 0\).
    eta: Arc<dyn Fn(f64, f64) -> f64 + Send + Sync>,
}

impl Data {
    /// Data::new(grid, parameters, eta) -> Result<Data, ProjectError>
    ///
    /// Проверенная статическая постановка.
    ///
    /// # Arguments
    /// - `grid`: тензорная сетка. Линии начинаются в нуле и возрастают.
    /// - `parameters`: `D`, `ν`, плотность, подушка, `k_s`, площадка нагрузки и `q`.
    ///   `D` положительна, `ν` лежит в `(-1, 1/2)`, плотность положительна,
    ///   края площадок лежат на линиях сетки, `k_s` конечен и неотрицателен, `q` конечно.
    /// - `eta`: вязкость изгиба \(\eta(x,y)\). В каждом узле конечная и неотрицательная.
    ///
    /// # Description
    /// Конструктор отвергает материал вне допустимого диапазона и площадку,
    /// которая не лежит на сетке. Сохранённая постановка — вход статического
    /// решения. Плотность и вязкость хранятся для следующего динамического этапа.
    /// Плотность этим решением не используется.
    ///
    /// # Returns
    /// - `Data`: проверенная постановка.
    ///
    /// # Example
    /// ```
    /// use plate_bending::data::{Bending, Data, ProblemParameters};
    /// use plate_bending::grid::Grid;
    ///
    /// let grid = Grid::new(&[0.0, 1.0], &[0.0, 1.0]).unwrap();
    /// let data = Data::new(
    ///     grid,
    ///     ProblemParameters {
    ///         bending: Bending {
    ///             flexural: 1.0,
    ///             nu: 0.3,
    ///         },
    ///         density: 1.0,
    ///         pillow: [0.0, 1.0, 0.0, 1.0],
    ///         ks: 0.0,
    ///         load: [0.0, 1.0, 0.0, 1.0],
    ///         q: 1.0,
    ///     },
    ///     |_, _| 0.0,
    /// )
    /// .unwrap();
    /// assert_eq!(data.q(), 1.0);
    /// ```
    pub fn new(
        grid: Grid,
        parameters: ProblemParameters,
        eta: impl Fn(f64, f64) -> f64 + Send + Sync + 'static,
    ) -> ProjectResult<Self> {
        let ProblemParameters {
            bending,
            density,
            pillow,
            ks,
            load,
            q,
        } = parameters;
        bending.check()?;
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
        check_eta(&eta, &grid)?;
        let pillow = Patch::aligned(&grid, pillow[0], pillow[1], pillow[2], pillow[3])?;
        let load = Patch::aligned(&grid, load[0], load[1], load[2], load[3])?;
        Ok(Self {
            grid,
            bending,
            density,
            pillow,
            ks,
            load,
            q,
            eta: Arc::new(eta),
        })
    }

    /// Первый безразмерный опыт.
    pub fn stage_one() -> ProjectResult<Self> {
        let grid = Grid::new(&[0.0, 0.2, 0.5, 0.8, 1.0], &[0.0, 0.25, 0.5, 0.75, 1.0])?;
        Self::new(
            grid,
            ProblemParameters {
                bending: Bending {
                    flexural: 1.0,
                    nu: 0.3,
                },
                density: 1.0,
                pillow: [0.2, 0.8, 0.25, 0.75],
                ks: 10.0,
                load: [0.2, 0.5, 0.5, 0.75],
                q: 1.0,
            },
            |_, _| 0.0,
        )
    }

    /// Сетка постановки.
    pub fn grid(&self) -> &Grid {
        &self.grid
    }

    /// Изгибная жёсткость и коэффициент Пуассона постановки.
    pub fn bending(&self) -> Bending {
        self.bending
    }

    /// Изгибная жёсткость постановки.
    pub fn flexural(&self) -> f64 {
        self.bending.flexural
    }

    /// Коэффициент Пуассона постановки.
    pub fn nu(&self) -> f64 {
        self.bending.nu
    }

    /// Поверхностная плотность постановки.
    pub fn density(&self) -> f64 {
        self.density
    }

    /// Площадка подушки.
    pub fn pillow(&self) -> Patch {
        self.pillow
    }

    /// Коэффициент подушки.
    pub fn ks(&self) -> f64 {
        self.ks
    }

    /// Площадка нагрузки.
    pub fn load(&self) -> Patch {
        self.load
    }

    /// Постоянная нагрузка.
    pub fn q(&self) -> f64 {
        self.q
    }

    /// Числа постановки без сетки и вязкости.
    pub fn parameters(&self) -> ProblemParameters {
        ProblemParameters {
            bending: self.bending,
            density: self.density,
            pillow: [
                self.pillow.x0,
                self.pillow.x1,
                self.pillow.y0,
                self.pillow.y1,
            ],
            ks: self.ks,
            load: [self.load.x0, self.load.x1, self.load.y0, self.load.y1],
            q: self.q,
        }
    }

    /// Вязкость изгиба \(\eta(x,y)\) в точке пластины.
    pub fn eta(&self, x: f64, y: f64) -> f64 {
        (self.eta)(x, y)
    }

    /// Лежит ли прямоугольник `(i, j)` на площадке подушки.
    pub fn on_pillow(&self, i: usize, j: usize) -> ProjectResult<bool> {
        element_inside(&self.grid, self.pillow, i, j)
    }

    /// Лежит ли прямоугольник `(i, j)` на площадке нагрузки.
    pub fn on_load(&self, i: usize, j: usize) -> ProjectResult<bool> {
        element_inside(&self.grid, self.load, i, j)
    }

    /// Заменить постановку её безразмерным видом.
    ///
    /// Длины делятся на \(L_0\), жёсткость на \(D_0\), плотность на \(m_0\).
    /// Масштаб нагрузки — \(D_0 W_0/L_0^4\), масштаб подушки — \(D_0/L_0^4\).
    /// Вязкость имеет размерность времени, поэтому
    /// \(\eta'(x',y')=\eta(L_0 x',L_0 y')/T_0\) при
    /// \(T_0=L_0^2\sqrt{m_0/D_0}\). Коэффициент Пуассона не меняется.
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
        let t0 = l0 * l0 * (m0 / d0).sqrt();
        let previous_eta = Arc::clone(&self.eta);
        Self::new(
            grid,
            ProblemParameters {
                bending: Bending {
                    flexural: self.bending.flexural / d0,
                    nu: self.bending.nu,
                },
                density: self.density / m0,
                pillow: divide_patch(self.pillow, l0),
                ks: self.ks / k0,
                load: divide_patch(self.load, l0),
                q: self.q / q0,
            },
            move |x, y| previous_eta(x * l0, y * l0) / t0,
        )
    }
}

/// Разделить каждое значение в `lines` на `scale`.
fn divide_by(lines: &[f64], scale: f64) -> Vec<f64> {
    lines.iter().map(|value| value / scale).collect()
}

/// Разделить края площадки на `scale`.
fn divide_patch(patch: Patch, scale: f64) -> [f64; 4] {
    [
        patch.x0 / scale,
        patch.x1 / scale,
        patch.y0 / scale,
        patch.y1 / scale,
    ]
}

impl fmt::Debug for Data {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Data")
            .field("grid", &self.grid)
            .field("bending", &self.bending)
            .field("density", &self.density)
            .field("pillow", &self.pillow)
            .field("ks", &self.ks)
            .field("load", &self.load)
            .field("q", &self.q)
            .field("eta", &"function")
            .finish()
    }
}

/// Отвергнуть вязкость, которая отрицательна или неконечна в узле сетки.
fn check_eta(eta: &impl Fn(f64, f64) -> f64, grid: &Grid) -> ProjectResult<()> {
    for (i, j) in grid.nodes() {
        let (x, y) = (grid.x_lines()[i], grid.y_lines()[j]);
        let value = eta(x, y);
        if !value.is_finite() || value < 0.0 {
            return Err(ProjectError::InvalidArgs(format!(
                "viscosity must be finite and non-negative at node ({i}, {j}) = ({x}, {y})"
            )));
        }
    }
    Ok(())
}

/// Лежит ли значение на одной из линий.
fn on_line(lines: &[f64], value: f64) -> bool {
    lines.contains(&value)
}

/// Лежит ли элемент внутри площадки.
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
    use super::{Bending, Data, ProblemParameters};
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
            ProblemParameters {
                bending: Bending {
                    flexural: 1.0,
                    nu: 0.3,
                },
                density: 1.0,
                pillow: [0.1, 0.8, 0.25, 0.75],
                ks: 10.0,
                load: [0.2, 0.5, 0.5, 0.75],
                q: 1.0,
            },
            |_, _| 0.0,
        );
        assert!(broken.is_err());
    }

    #[test]
    fn scale_uses_length_stiffness_density_and_deflection() {
        let grid = Grid::new(&[0.0, 2.0], &[0.0, 0.5]).unwrap();
        let data = Data::new(
            grid,
            ProblemParameters {
                bending: Bending {
                    flexural: 4.0,
                    nu: 0.3,
                },
                density: 3.0,
                pillow: [0.0, 2.0, 0.0, 0.5],
                ks: 8.0,
                load: [0.0, 2.0, 0.0, 0.5],
                q: 1.0,
            },
            |x, _| 0.02 * (1.0 + x),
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
        let t0 = 4.0 * (0.75_f64).sqrt();
        assert_eq!(scaled.eta(0.0, 0.0), 0.02 / t0);
        assert_eq!(scaled.eta(1.0, 0.0), 0.06 / t0);
    }

    #[test]
    fn negative_viscosity_is_rejected() {
        let grid = Grid::new(&[0.0, 1.0], &[0.0, 1.0]).unwrap();
        let broken = Data::new(
            grid,
            ProblemParameters {
                bending: Bending {
                    flexural: 1.0,
                    nu: 0.3,
                },
                density: 1.0,
                pillow: [0.0, 1.0, 0.0, 1.0],
                ks: 0.0,
                load: [0.0, 1.0, 0.0, 1.0],
                q: 0.0,
            },
            |_, _| -0.02,
        );
        assert!(broken.is_err());
    }
}
