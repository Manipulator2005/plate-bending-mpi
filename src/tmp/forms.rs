//! Заглушка: масса, подушка и нагрузка одного прямоугольника.
//!
//! Масса и подушка — одна и та же форма `∫ c N_r N_s dΩ` с разным
//! множителем: `c = ρh` для массы и `c = ks` для подушки. Нагрузка —
//! `∫ q N_r dΩ` при постоянном `q`. Квадратура та же, что у изгиба:
//! четыре узла Гаусса по каждому направлению.

use crate::BfsAndGeometry::bfs::{GAUSS_POINTS, GAUSS_WEIGHTS, basis_at};
use crate::errors::{ProjectError, ProjectResult};

fn check_weight(weight: f64, name: &str) -> ProjectResult<()> {
    if !weight.is_finite() || weight < 0.0 {
        return Err(ProjectError::InvalidArgs(format!(
            "{name} должен быть конечным и неотрицательным"
        )));
    }
    Ok(())
}

/// Действие формы `∫ weight N_r N_s dΩ` на шестнадцать значений `u`.
fn value_action(hx: f64, hy: f64, weight: f64, u: &[f64; 16]) -> ProjectResult<[f64; 16]> {
    let mut force = [0.0; 16];
    for (&xi, &wa) in GAUSS_POINTS.iter().zip(&GAUSS_WEIGHTS) {
        for (&eta, &wb) in GAUSS_POINTS.iter().zip(&GAUSS_WEIGHTS) {
            let basis = basis_at(xi, eta, hx, hy)?;
            let deflection: f64 = u.iter().zip(basis.n).map(|(value, n)| value * n).sum();
            let scale = wa * wb * hx * hy * weight * deflection;
            for (slot, n) in force.iter_mut().zip(basis.n) {
                *slot += scale * n;
            }
        }
    }
    Ok(force)
}

/// Диагональ формы `∫ weight N_r N_s dΩ`.
fn value_diagonal(hx: f64, hy: f64, weight: f64) -> ProjectResult<[f64; 16]> {
    let mut diagonal = [0.0; 16];
    for (&xi, &wa) in GAUSS_POINTS.iter().zip(&GAUSS_WEIGHTS) {
        for (&eta, &wb) in GAUSS_POINTS.iter().zip(&GAUSS_WEIGHTS) {
            let basis = basis_at(xi, eta, hx, hy)?;
            let scale = wa * wb * hx * hy * weight;
            for (slot, n) in diagonal.iter_mut().zip(basis.n) {
                *slot += scale * n * n;
            }
        }
    }
    Ok(diagonal)
}

/// element_mass_action(hx, hy, density, u) -> Result<\[f64; 16\], ProjectError>
///
/// Сила согласованной массы одного прямоугольника: `M^e u`.
///
/// # Arguments
/// - `hx`, `hy`: размеры элемента. Конечные и положительные.
/// - `density`: поверхностная плотность `ρh`. Неотрицательная.
/// - `u`: шестнадцать степеней свободы прямоугольника.
///
/// # Description
/// `M^e_rs = ∫ ρh N_r N_s dΩ`. Внедиагональные члены сохраняются.
///
/// # Returns
/// - `[f64; 16]`: сила элемента в локальном порядке степеней свободы.
///
/// # Example
/// ```
/// use plate_bending::tmp::forms::element_mass_action;
///
/// let mut u = [0.0; 16];
/// for corner in 0..4 {
///     u[4 * corner] = 1.0;
/// }
/// let force = element_mass_action(0.5, 2.0, 3.0, &u).unwrap();
/// let total: f64 = (0..4).map(|corner| force[4 * corner]).sum();
/// assert!((total - 3.0).abs() < 1e-12);
/// ```
pub fn element_mass_action(
    hx: f64,
    hy: f64,
    density: f64,
    u: &[f64; 16],
) -> ProjectResult<[f64; 16]> {
    check_weight(density, "поверхностная плотность")?;
    value_action(hx, hy, density, u)
}

/// Диагональ массы одного прямоугольника: `∫ ρh N_r² dΩ`.
pub fn element_mass_diagonal(hx: f64, hy: f64, density: f64) -> ProjectResult<[f64; 16]> {
    check_weight(density, "поверхностная плотность")?;
    value_diagonal(hx, hy, density)
}

/// Сила подушки одного прямоугольника: `∫ ks N_r N_s dΩ` на `u`.
///
/// Вызывающий проверяет, что прямоугольник лежит на площадке подушки.
pub fn element_support_action(
    hx: f64,
    hy: f64,
    ks: f64,
    u: &[f64; 16],
) -> ProjectResult<[f64; 16]> {
    check_weight(ks, "коэффициент подушки")?;
    value_action(hx, hy, ks, u)
}

/// Диагональ подушки одного прямоугольника: `∫ ks N_r² dΩ`.
pub fn element_support_diagonal(hx: f64, hy: f64, ks: f64) -> ProjectResult<[f64; 16]> {
    check_weight(ks, "коэффициент подушки")?;
    value_diagonal(hx, hy, ks)
}

/// Вектор нагрузки одного прямоугольника при постоянном давлении: `∫ q N_r dΩ`.
///
/// Вызывающий проверяет, что прямоугольник лежит на площадке нагрузки.
pub fn element_load(hx: f64, hy: f64, q: f64) -> ProjectResult<[f64; 16]> {
    if !q.is_finite() {
        return Err(ProjectError::Numerical(
            "давление должно быть конечным".into(),
        ));
    }
    let mut load = [0.0; 16];
    for (&xi, &wa) in GAUSS_POINTS.iter().zip(&GAUSS_WEIGHTS) {
        for (&eta, &wb) in GAUSS_POINTS.iter().zip(&GAUSS_WEIGHTS) {
            let basis = basis_at(xi, eta, hx, hy)?;
            let scale = wa * wb * hx * hy * q;
            for (slot, n) in load.iter_mut().zip(basis.n) {
                *slot += scale * n;
            }
        }
    }
    Ok(load)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ElementalFormsOfLoadAndSupport::load::assemble_load;
    use crate::ElementalFormsOfLoadAndSupport::support::{support_action, support_diagonal};
    use crate::data::Data;

    fn sample() -> [f64; 16] {
        std::array::from_fn(|r| ((r * 7 + 3) % 11) as f64 - 5.0)
    }

    #[test]
    fn mass_is_symmetric_and_its_diagonal_matches_the_action() {
        let (hx, hy, density) = (0.3, 0.25, 2.0);
        let columns: Vec<[f64; 16]> = (0..16)
            .map(|s| {
                let mut unit = [0.0; 16];
                unit[s] = 1.0;
                element_mass_action(hx, hy, density, &unit).unwrap()
            })
            .collect();
        let diagonal = element_mass_diagonal(hx, hy, density).unwrap();
        for r in 0..16 {
            assert!((columns[r][r] - diagonal[r]).abs() < 1e-15);
            assert!(diagonal[r] > 0.0);
            for (column, &value) in columns.iter().zip(&columns[r]) {
                assert!((column[r] - value).abs() < 1e-15);
            }
        }
    }

    #[test]
    fn element_forms_agree_with_the_global_stage_one_assembly() {
        let data = Data::stage_one().unwrap();
        let grid = data.grid();
        let n = grid.n_dofs();
        let u: Vec<f64> = (0..n).map(|k| ((k * 37 + 11) % 23) as f64 / 7.0).collect();

        let mut action = vec![0.0; n];
        let mut diagonal = vec![0.0; n];
        let mut load = vec![0.0; n];
        for i in 0..grid.n_x() {
            for j in 0..grid.n_y() {
                let (hx, hy) = (grid.h_xi(i).unwrap(), grid.h_yi(j).unwrap());
                let dofs = grid.element_dofs(i, j).unwrap();
                if data.on_pillow(i, j).unwrap() {
                    let local = std::array::from_fn(|r| u[dofs[r]]);
                    let force = element_support_action(hx, hy, data.ks(), &local).unwrap();
                    let diag = element_support_diagonal(hx, hy, data.ks()).unwrap();
                    for r in 0..16 {
                        action[dofs[r]] += force[r];
                        diagonal[dofs[r]] += diag[r];
                    }
                }
                if data.on_load(i, j).unwrap() {
                    let local = element_load(hx, hy, data.q()).unwrap();
                    for r in 0..16 {
                        load[dofs[r]] += local[r];
                    }
                }
            }
        }

        let mut want_action = vec![0.0; n];
        support_action(grid, data.pillow(), data.ks(), &u, &mut want_action).unwrap();
        let mut want_diagonal = vec![0.0; n];
        support_diagonal(grid, data.pillow(), data.ks(), &mut want_diagonal).unwrap();
        let mut want_load = vec![0.0; n];
        let q = data.q();
        assemble_load(grid, data.load(), move |_, _| q, &mut want_load).unwrap();
        for k in 0..n {
            assert!((action[k] - want_action[k]).abs() < 1e-12);
            assert!((diagonal[k] - want_diagonal[k]).abs() < 1e-12);
            assert!((load[k] - want_load[k]).abs() < 1e-12);
        }
    }

    #[test]
    fn sample_action_is_finite_and_bad_weights_are_rejected() {
        let force = element_mass_action(1.0, 1.0, 1.0, &sample()).unwrap();
        assert!(force.iter().all(|value| value.is_finite()));
        assert!(element_mass_action(1.0, 1.0, -1.0, &sample()).is_err());
        assert!(element_support_diagonal(1.0, 1.0, f64::NAN).is_err());
        assert!(element_load(1.0, 1.0, f64::INFINITY).is_err());
    }
}
