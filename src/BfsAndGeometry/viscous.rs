//! Вязкая изгибная форма прямоугольника и её действие на пластину.
//!
//! Модуль строит матрицу одного элемента, интегрируя кривизны базиса
//! с местной вязкостью η(x, y), и применяет ту же форму к каждому
//! прямоугольнику сетки.

use crate::BfsAndGeometry::bending::{LocalMatrix, assemble_elements, material};
use crate::BfsAndGeometry::bfs::{GAUSS_POINTS, GAUSS_WEIGHTS, basis_at};
use crate::errors::{ProjectError, ProjectResult};
use crate::grid::Grid;

/// Прямоугольник вязкой формы: левый нижний угол и размеры элемента.
#[derive(Clone, Copy, Debug)]
pub struct Rectangle {
    pub x0: f64,
    pub y0: f64,
    pub hx: f64,
    pub hy: f64,
}

impl Rectangle {
    /// Прямоугольник столбца `i` и строки `j` сетки.
    /// Угол — `(x_lines[i], y_lines[j])`, ширина — `h_xi(i)`, высота — `h_yi(j)`.
    pub fn from_grid(grid: &Grid, i: usize, j: usize) -> ProjectResult<Self> {
        let hx = grid.h_xi(i)?;
        let hy = grid.h_yi(j)?;
        Ok(Self {
            x0: grid.x_lines()[i],
            y0: grid.y_lines()[j],
            hx,
            hy,
        })
    }
}

fn matvec3(q: &[[f64; 3]; 3], b: &[f64; 3]) -> [f64; 3] {
    std::array::from_fn(|i| q[i][0] * b[0] + q[i][1] * b[1] + q[i][2] * b[2])
}

fn dot3(a: &[f64; 3], b: &[f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn check_material(flexural: f64, nu: f64) -> ProjectResult<()> {
    if !flexural.is_finite() || flexural <= 0.0 || !(-1.0 < nu && nu < 0.5) {
        return Err(ProjectError::InvalidArgs(
            "Изгибная жёсткость должна быть положительной, а коэффициент Пуассона лежать в (−1, 1/2)".into(),
        ));
    }
    Ok(())
}

fn viscosity_at(eta: &impl Fn(f64, f64) -> f64, x: f64, y: f64) -> ProjectResult<f64> {
    let viscosity = eta(x, y);
    if !viscosity.is_finite() || viscosity < 0.0 {
        return Err(ProjectError::InvalidArgs(format!(
            "Вязкость изгиба в точке ({x}, {y}) должна быть неотрицательной и конечной, получено {viscosity}"
        )));
    }
    Ok(viscosity)
}

/// viscous_matrix(rectangle, eta, flexural, nu) -> Result<(LocalMatrix, \[f64; 16\]), ProjectError>
///
/// Вязкая изгибная матрица одного прямоугольника и её диагональ.
///
/// # Arguments
/// - `rectangle`: угол `(x0, y0)`, ширина `hx` и высота `hy`. Размеры конечные и положительные.
/// - `eta`: вязкость изгиба `η(x, y)` в координатах пластины. Конечная и неотрицательная.
/// - `flexural`: изгибная жёсткость `D`. Положительная.
/// - `nu`: коэффициент Пуассона. Лежит в `(-1, 1/2)`.
///
/// # Description
/// Матрица — интеграл `η(x, y) b(z)^T Q b(u)` по прямоугольнику.
/// В точке Гаусса `x = x0 + xi * hx`, `y = y0 + eta_g * hy`.
/// `Q` собирается из `D` и `nu`. Интегрирование — квадратура Гаусса
/// по четырём узлам в каждом направлении. Матрица симметрична. Диагональ
/// возвращается отдельно.
///
/// # Returns
/// - `LocalMatrix`: матрица элемента, 16 на 16.
/// - `[f64; 16]`: её диагональ.
///
/// # Example
/// ```
/// use plate_bending::BfsAndGeometry::viscous::{Rectangle, viscous_matrix};
///
/// let rectangle = Rectangle { x0: 0.0, y0: 0.0, hx: 1.0, hy: 1.0 };
/// let eta = |x: f64, _y: f64| 0.02 * (1.0 + x);
/// let (matrix, diagonal) = viscous_matrix(rectangle, &eta, 1.0, 0.3).unwrap();
/// assert_eq!(matrix.len(), 16);
/// assert!(diagonal.iter().all(|value| *value > 0.0));
/// ```
pub fn viscous_matrix(
    rectangle: Rectangle,
    eta: &impl Fn(f64, f64) -> f64,
    flexural: f64,
    nu: f64,
) -> ProjectResult<(LocalMatrix, [f64; 16])> {
    check_material(flexural, nu)?;
    let Rectangle { x0, y0, hx, hy } = rectangle;
    let q_matrix = material(flexural, nu);
    let mut k = [[0.0; 16]; 16];
    for (&xi, &wa) in GAUSS_POINTS.iter().zip(&GAUSS_WEIGHTS) {
        for (&eta_g, &wb) in GAUSS_POINTS.iter().zip(&GAUSS_WEIGHTS) {
            let basis = basis_at(xi, eta_g, hx, hy)?;
            let viscosity = viscosity_at(eta, x0 + xi * hx, y0 + eta_g * hy)?;
            let weight = wa * wb * hx * hy * viscosity;
            for (s, basis_curvature_s) in basis.b.iter().enumerate() {
                let q_curvature = matvec3(&q_matrix, basis_curvature_s);
                for (r, basis_curvature_r) in basis.b.iter().enumerate().take(s + 1) {
                    let value = weight * dot3(basis_curvature_r, &q_curvature);
                    k[r][s] += value;
                    if r != s {
                        k[s][r] += value;
                    }
                }
            }
        }
    }
    let diagonal = std::array::from_fn(|r| k[r][r]);
    Ok((k, diagonal))
}

/// element_viscous_action(rectangle, eta, flexural, nu, u) -> Result<\[f64; 16\], ProjectError>
///
/// Вязкая сила одного прямоугольника без хранения матрицы элемента.
///
/// # Arguments
/// - `rectangle`: угол `(x0, y0)`, ширина `hx` и высота `hy`. Размеры конечные и положительные.
/// - `eta`: вязкость изгиба `η(x, y)` в координатах пластины. Конечная и неотрицательная.
/// - `flexural`: изгибная жёсткость `D`. Положительная.
/// - `nu`: коэффициент Пуассона. Лежит в `(-1, 1/2)`.
/// - `u`: шестнадцать степеней свободы прямоугольника.
///
/// # Description
/// В каждой точке Гаусса кривизна `u` умножается на `Q`.
/// Результат сворачивается с каждой кривизной базиса и накапливается
/// с весом Гаусса, площадью элемента и вязкостью `η(x, y)`,
/// где `x = x0 + xi * hx`, `y = y0 + eta_g * hy`. Произведение совпадает
/// с `viscous_matrix * u`.
///
/// # Returns
/// - `[f64; 16]`: сила элемента в локальном порядке степеней свободы.
///
/// # Example
/// ```
/// use plate_bending::BfsAndGeometry::viscous::{Rectangle, element_viscous_action};
///
/// let rectangle = Rectangle { x0: 0.0, y0: 0.0, hx: 1.0, hy: 1.0 };
/// let eta = |x: f64, _y: f64| 0.02 * (1.0 + x);
/// let force = element_viscous_action(rectangle, &eta, 1.0, 0.3, &[0.0; 16]).unwrap();
/// assert!(force.iter().all(|value| *value == 0.0));
/// ```
pub fn element_viscous_action(
    rectangle: Rectangle,
    eta: &impl Fn(f64, f64) -> f64,
    flexural: f64,
    nu: f64,
    u: &[f64; 16],
) -> ProjectResult<[f64; 16]> {
    check_material(flexural, nu)?;
    let Rectangle { x0, y0, hx, hy } = rectangle;
    let q_matrix = material(flexural, nu);
    let mut force = [0.0; 16];
    for (&xi, &wa) in GAUSS_POINTS.iter().zip(&GAUSS_WEIGHTS) {
        for (&eta_g, &wb) in GAUSS_POINTS.iter().zip(&GAUSS_WEIGHTS) {
            let basis = basis_at(xi, eta_g, hx, hy)?;
            let mut curvature = [0.0; 3];
            for (coeff, curvature_s) in u.iter().zip(&basis.b) {
                for c in 0..3 {
                    curvature[c] += coeff * curvature_s[c];
                }
            }
            let q_curvature = matvec3(&q_matrix, &curvature);
            let viscosity = viscosity_at(eta, x0 + xi * hx, y0 + eta_g * hy)?;
            let weight = wa * wb * hx * hy * viscosity;
            for (force_r, basis_curvature) in force.iter_mut().zip(&basis.b) {
                *force_r += weight * dot3(basis_curvature, &q_curvature);
            }
        }
    }
    Ok(force)
}

/// viscous_action(grid, eta, flexural, nu, u, v, nthreads) -> Result<(), ProjectError>
///
/// Прибавить к `v` вязкую изгибную силу пластины на поле `u`.
///
/// # Arguments
/// - `grid`: тензорная сетка прямоугольников.
/// - `eta`: вязкость изгиба `η(x, y)`, обычно `|x, y| data.eta(x, y)`.
/// - `flexural`: изгибная жёсткость `D`. Положительная.
/// - `nu`: коэффициент Пуассона. Лежит в `(-1, 1/2)`.
/// - `u`: глобальный прогиб длины `grid.n_dofs()`.
/// - `v`: глобальная сила. Силы элементов прибавляются к ней.
/// - `nthreads`: число кусков Rayon. Не меньше 1.
///
/// # Description
/// Каждый прямоугольник посещается один раз. Его шестнадцать степеней
/// свободы читаются из `u`. Сила элемента считается `element_viscous_action`
/// на прямоугольнике `Rectangle::from_grid`.
/// Результат прибавляется к тем же глобальным номерам в `v`. Вызывающий
/// обнуляет `v`, если нужно произведение `C u` с нуля.
///
/// # Returns
/// - `()`: `v` обновлён. Ошибка возвращается, если длина вектора, материал или вязкость недопустимы.
///
/// # Example
/// ```
/// use plate_bending::BfsAndGeometry::viscous::viscous_action;
/// use plate_bending::grid::Grid;
///
/// let grid = Grid::new(&[0.0, 1.0], &[0.0, 1.0]).unwrap();
/// let eta = |x: f64, _y: f64| 0.02 * (1.0 + x);
/// let u = vec![0.0; grid.n_dofs()];
/// let mut v = vec![0.0; grid.n_dofs()];
/// viscous_action(&grid, &eta, 1.0, 0.3, &u, &mut v, 1).unwrap();
/// assert!(v.iter().all(|value| *value == 0.0));
/// ```
pub fn viscous_action(
    grid: &Grid,
    eta: &(impl Fn(f64, f64) -> f64 + Sync),
    flexural: f64,
    nu: f64,
    u: &[f64],
    v: &mut [f64],
    nthreads: usize,
) -> ProjectResult<()> {
    check_material(flexural, nu)?;
    if u.len() != grid.n_dofs() {
        return Err(ProjectError::DimensionMismatch(format!(
            "Вязкое действие ожидает вектор u длины {}, а получило {}",
            grid.n_dofs(),
            u.len()
        )));
    }
    let element = viscous_element(eta, flexural, nu);
    assemble_elements(grid, nthreads, v, |i, j, dofs| {
        element(grid, i, j, &std::array::from_fn(|r| u[dofs[r]]))
    })
}

/// viscous_element(eta, flexural, nu) -> impl Fn(&Grid, usize, usize, &\[f64; 16\]) -> Result<\[f64; 16\], ProjectError>
///
/// Локальный оператор `C_b`: вязкая сила прямоугольника `(i, j)` сетки на его
/// шестнадцати степенях свободы. Прямоугольник берётся из сетки, `eta`, `D` и `nu` запомнены.
///
/// # Example
/// ```
/// use plate_bending::BfsAndGeometry::viscous::viscous_element;
/// use plate_bending::grid::Grid;
///
/// let grid = Grid::new(&[0.0, 1.0], &[0.0, 1.0]).unwrap();
/// let eta = |x: f64, _y: f64| 0.02 * (1.0 + x);
/// let force = viscous_element(&eta, 1.0, 0.3)(&grid, 0, 0, &[0.0; 16]).unwrap();
/// assert!(force.iter().all(|value| *value == 0.0));
/// ```
pub fn viscous_element<'a>(
    eta: &'a (impl Fn(f64, f64) -> f64 + Sync),
    flexural: f64,
    nu: f64,
) -> impl Fn(&Grid, usize, usize, &[f64; 16]) -> ProjectResult<[f64; 16]> + Sync + 'a {
    move |grid, i, j, u| {
        element_viscous_action(Rectangle::from_grid(grid, i, j)?, eta, flexural, nu, u)
    }
}

/// viscous_element_diagonal(eta, flexural, nu) -> impl Fn(&Grid, usize, usize, &\[f64; 16\]) -> Result<\[f64; 16\], ProjectError>
///
/// Диагональ матрицы `C_b` прямоугольника `(i, j)`: шестнадцать чисел локальной
/// матрицы. Последний аргумент не читается, он совпадает с аргументом локального
/// оператора. При `η = 0` в прямоугольнике диагональ нулевая, обращать её
/// отдельно от `M` и `K` нельзя.
///
/// # Example
/// ```
/// use plate_bending::BfsAndGeometry::viscous::viscous_element_diagonal;
/// use plate_bending::grid::Grid;
///
/// let grid = Grid::new(&[0.0, 1.0], &[0.0, 1.0]).unwrap();
/// let eta = |x: f64, _y: f64| 0.02 * (1.0 + x);
/// let diagonal = viscous_element_diagonal(&eta, 1.0, 0.3)(&grid, 0, 0, &[0.0; 16]).unwrap();
/// assert!(diagonal.iter().all(|value| *value > 0.0));
/// ```
pub fn viscous_element_diagonal<'a>(
    eta: &'a (impl Fn(f64, f64) -> f64 + Sync),
    flexural: f64,
    nu: f64,
) -> impl Fn(&Grid, usize, usize, &[f64; 16]) -> ProjectResult<[f64; 16]> + Sync + 'a {
    move |grid, i, j, _| Ok(viscous_matrix(Rectangle::from_grid(grid, i, j)?, eta, flexural, nu)?.1)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(got: f64, want: f64, tol: f64) -> bool {
        (got - want).abs() / want.abs().max(1.0) <= tol
    }

    /// Вязкость второго этапа при `L_x = 1`.
    fn stage_two_eta(x: f64, _y: f64) -> f64 {
        0.02 * (1.0 + x)
    }

    fn mat_vec(k: &LocalMatrix, u: &[f64; 16]) -> [f64; 16] {
        std::array::from_fn(|r| (0..16).map(|s| k[r][s] * u[s]).sum())
    }

    #[test]
    fn unit_square_cells_match_exact_fractions() {
        let (k, diag) = viscous_matrix(
            Rectangle {
                x0: 0.0,
                y0: 0.0,
                hx: 1.0,
                hy: 1.0,
            },
            &stage_two_eta,
            1.0,
            0.3,
        )
        .unwrap();
        assert!(close(k[0][0], 2823.0 / 8750.0, 1e-12));
        assert!(close(k[0][4], -1521.0 / 8750.0, 1e-12));
        assert!(close(k[0][1], 58.0 / 625.0, 1e-12));
        for r in 0..16 {
            assert_eq!(diag[r], k[r][r]);
            for (s, row) in k.iter().enumerate() {
                assert_eq!(k[r][s], row[r]);
            }
        }
    }

    #[test]
    fn rigid_motions_do_not_bend_the_plate() {
        let (k, _) = viscous_matrix(
            Rectangle {
                x0: 0.0,
                y0: 0.0,
                hx: 1.0,
                hy: 1.0,
            },
            &stage_two_eta,
            1.0,
            0.3,
        )
        .unwrap();
        let fields: [fn(f64, f64) -> [f64; 4]; 3] = [
            |_, _| [1.0, 0.0, 0.0, 0.0],
            |x, _| [x, 1.0, 0.0, 0.0],
            |_, y| [y, 0.0, 1.0, 0.0],
        ];
        for f in fields {
            let mut u = [0.0; 16];
            for (c, (a, b)) in crate::BfsAndGeometry::bfs::CORNERS.into_iter().enumerate() {
                u[4 * c..4 * c + 4].copy_from_slice(&f(a as f64, b as f64));
            }
            assert!(mat_vec(&k, &u).iter().all(|v| v.abs() <= 1e-12));
        }
        let mut twist = [0.0; 16];
        for (c, (a, b)) in crate::BfsAndGeometry::bfs::CORNERS.into_iter().enumerate() {
            let (x, y) = (a as f64, b as f64);
            twist[4 * c..4 * c + 4].copy_from_slice(&[x * y, y, x, 1.0]);
        }
        assert!(mat_vec(&k, &twist).iter().any(|v| v.abs() > 1e-3));
    }

    #[test]
    fn shifted_rectangle_uses_physical_x() {
        let (k, _) = viscous_matrix(
            Rectangle {
                x0: 0.2,
                y0: 0.0,
                hx: 0.3,
                hy: 0.25,
            },
            &stage_two_eta,
            1.0,
            0.3,
        )
        .unwrap();
        assert!(close(k[0][0], 18789.0 / 4375.0, 1e-12));
    }

    #[test]
    fn stored_matrix_and_gauss_action_agree() {
        let rectangle = Rectangle {
            x0: 0.2,
            y0: 0.0,
            hx: 0.3,
            hy: 0.25,
        };
        let (k, _) = viscous_matrix(rectangle, &stage_two_eta, 1.0, 0.3).unwrap();
        let u: [f64; 16] = std::array::from_fn(|r| ((r * 7 + 3) % 11) as f64 - 5.0);
        let stored = mat_vec(&k, &u);
        let on_the_fly = element_viscous_action(rectangle, &stage_two_eta, 1.0, 0.3, &u).unwrap();
        for (a, b) in stored.iter().zip(on_the_fly) {
            assert!(close(*a, b, 1e-12));
        }
    }

    fn stage_one() -> Grid {
        Grid::new(&[0.0, 0.2, 0.5, 0.8, 1.0], &[0.0, 0.25, 0.5, 0.75, 1.0]).unwrap()
    }

    #[test]
    fn from_grid_reads_column_and_row() {
        let grid = stage_one();
        let rectangle = Rectangle::from_grid(&grid, 1, 2).unwrap();
        assert_eq!(rectangle.x0, 0.2);
        assert_eq!(rectangle.y0, 0.5);
        assert_eq!(rectangle.hx, 0.3);
        assert_eq!(rectangle.hy, 0.25);
        assert!(Rectangle::from_grid(&grid, 4, 0).is_err());
        assert!(Rectangle::from_grid(&grid, 0, 4).is_err());
    }

    fn test_vector(n: usize) -> Vec<f64> {
        (0..n)
            .map(|k| ((k * 37 + 11) % 23) as f64 / 7.0 - 1.5)
            .collect()
    }

    #[test]
    fn global_action_equals_assembled_local_matrices() {
        let grid = stage_one();
        let u = test_vector(grid.n_dofs());
        let mut v = vec![0.0; grid.n_dofs()];
        viscous_action(&grid, &stage_two_eta, 1.0, 0.3, &u, &mut v, 3).unwrap();
        let mut expected = vec![0.0; grid.n_dofs()];
        for j in 0..grid.n_y() {
            for i in 0..grid.n_x() {
                let dofs = grid.element_dofs(i, j).unwrap();
                let (k, _) = viscous_matrix(
                    Rectangle {
                        x0: grid.x_lines()[i],
                        y0: grid.y_lines()[j],
                        hx: grid.h_xi(i).unwrap(),
                        hy: grid.h_yi(j).unwrap(),
                    },
                    &stage_two_eta,
                    1.0,
                    0.3,
                )
                .unwrap();
                let local = mat_vec(&k, &std::array::from_fn(|r| u[dofs[r]]));
                for (&g, val) in dofs.iter().zip(local) {
                    expected[g] += val;
                }
            }
        }
        for (a, b) in v.iter().zip(&expected) {
            assert!(close(*a, *b, 1e-12));
        }
    }

    #[test]
    fn global_plane_field_gives_zero() {
        let grid = stage_one();
        let mut u = vec![0.0; grid.n_dofs()];
        for (j, &y) in grid.y_lines().iter().enumerate() {
            for (i, &x) in grid.x_lines().iter().enumerate() {
                let dofs = grid.node_dofs(i, j).unwrap();
                u[dofs[0]] = 1.0 + 2.0 * x - 3.0 * y;
                u[dofs[1]] = 2.0;
                u[dofs[2]] = -3.0;
            }
        }
        let mut v = vec![0.0; grid.n_dofs()];
        viscous_action(&grid, &stage_two_eta, 1.0, 0.3, &u, &mut v, 4).unwrap();
        assert!(v.iter().all(|value| value.abs() <= 1e-10));
    }

    #[test]
    fn one_and_many_threads_agree() {
        let grid = stage_one();
        let u = test_vector(grid.n_dofs());
        let run = |nthreads: usize| {
            let mut v = vec![0.0; grid.n_dofs()];
            viscous_action(&grid, &stage_two_eta, 1.0, 0.3, &u, &mut v, nthreads).unwrap();
            v
        };
        let v1 = run(1);
        let norm = |x: &[f64]| x.iter().map(|a| a * a).sum::<f64>().sqrt();
        for nthreads in [2, 3, 4, 8, 64] {
            let vn = run(nthreads);
            let dv: Vec<f64> = v1.iter().zip(&vn).map(|(a, b)| a - b).collect();
            assert!(norm(&dv) <= 1e-7 * norm(&v1).max(1.0));
        }
    }

    #[test]
    fn action_adds_to_v_and_checks_lengths() {
        let grid = stage_one();
        let u = vec![0.0; grid.n_dofs()];
        let mut v = vec![1.0; grid.n_dofs()];
        viscous_action(&grid, &stage_two_eta, 1.0, 0.3, &u, &mut v, 2).unwrap();
        assert!(v.iter().all(|value| *value == 1.0));
        assert!(viscous_action(&grid, &stage_two_eta, 1.0, 0.3, &u[1..], &mut v, 2).is_err());
        assert!(viscous_action(&grid, &stage_two_eta, 1.0, 0.3, &u, &mut v[1..], 2).is_err());
        assert!(viscous_action(&grid, &stage_two_eta, -1.0, 0.3, &u, &mut v, 2).is_err());
        assert!(viscous_action(&grid, &stage_two_eta, 1.0, 0.3, &u, &mut v, 0).is_err());
    }

    #[test]
    fn zero_viscosity_gives_no_force_and_negative_is_rejected() {
        let grid = stage_one();
        let u = test_vector(grid.n_dofs());
        let mut v = vec![0.0; grid.n_dofs()];
        viscous_action(&grid, &|_, _| 0.0, 1.0, 0.3, &u, &mut v, 2).unwrap();
        assert!(v.iter().all(|value| *value == 0.0));
        assert!(viscous_action(&grid, &|_, _| -1e-3, 1.0, 0.3, &u, &mut v, 2).is_err());
        assert!(viscous_action(&grid, &|_, _| f64::NAN, 1.0, 0.3, &u, &mut v, 2).is_err());
    }

    #[test]
    fn local_operators_read_the_rectangle_from_the_grid() {
        let grid = stage_one();
        let u: [f64; 16] = std::array::from_fn(|r| ((r * 7 + 3) % 11) as f64 - 5.0);
        let element = viscous_element(&stage_two_eta, 1.0, 0.3);
        let element_diagonal = viscous_element_diagonal(&stage_two_eta, 1.0, 0.3);
        for j in 0..grid.n_y() {
            for i in 0..grid.n_x() {
                let rectangle = Rectangle::from_grid(&grid, i, j).unwrap();
                let want = element_viscous_action(rectangle, &stage_two_eta, 1.0, 0.3, &u).unwrap();
                assert_eq!(element(&grid, i, j, &u).unwrap(), want);
                let want = viscous_matrix(rectangle, &stage_two_eta, 1.0, 0.3)
                    .unwrap()
                    .1;
                assert_eq!(element_diagonal(&grid, i, j, &[0.0; 16]).unwrap(), want);
            }
        }
        assert!(element(&grid, grid.n_x(), 0, &u).is_err());
        let zero = viscous_element_diagonal(&|_, _| 0.0, 1.0, 0.3);
        assert!(
            zero(&grid, 0, 0, &[0.0; 16])
                .unwrap()
                .iter()
                .all(|value| *value == 0.0)
        );
    }
}
