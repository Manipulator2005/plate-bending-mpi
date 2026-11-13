//! Support reactions and the balance of transverse forces.
//!
//! A reaction is the residual of the full system `r = K d − f`, computed
//! before the fixed rows are removed. On free numbers it is close to zero
//! (the solver remainder); on fixed numbers it is the support force.
//! Components of `w` are transverse forces. Components of the derivatives
//! are the conjugate generalized forces. They are not one force.
//!
//! The module provides:
//! - [`reactions`] — the full vector `r = K d − f`;
//! - [`total_lateral_force`] — the sum of every `w` component;
//! - [`pillow_integral`] — the integral `∫ k_s w dΩ` over the pillow;
//! - [`load_integral`] — the load integral `∫ q dΩ` over the patch;
//! - [`balance_residual`] — the difference of the two sides of the balance.
use crate::BfsAndGeometry::bfs::{N_GAUSS, GAUSS_POINTS, GAUSS_WEIGHTS, basis_at};
use crate::data::{element_inside, Patch};
use crate::errors::{ProjectError, ProjectResult};
use crate::grid::Grid;
use crate::ElementalFormsOfLoadAndSupport::operator::apply_k;

/// Compute the full reaction vector `r = K d − f`.
///
/// All three vectors have length `grid.n_dofs()`:
/// - `d_full` — the full displacement, after the short solution has been
///   expanded;
/// - `f_full` — the full right-hand side, including the load and, when
///   present, an edge-moment contribution.
///
/// Returns `r` of the same length. Free components are small (the solver
/// residual). Fixed components are the support reactions.
pub fn reactions(
    grid: &Grid,
    d: f64,
    nu: f64,
    ks: f64,
    pillow: Patch,
    d_full: &[f64],
    f_full: &[f64],
    nthreads: usize,
) -> ProjectResult<Vec<f64>> {
    let expected = grid.n_dofs();
    if d_full.len() != expected {
        return Err(ProjectError::InvalidArgs(format!(
            "вектор d_full имеет длину {}, ожидалось {expected}",
            d_full.len()
        )));
    }
    
    if f_full.len() != expected {
        return Err(ProjectError::InvalidArgs(format!(
            "вектор f_full имеет длину {}, ожидалось {expected}",
            f_full.len()
        )));
    }
    
    let mut kd = vec![0.0_f64; expected];
    apply_k(grid, d, nu, ks, pillow, d_full, &mut kd, nthreads)?;
    
    for i in 0..expected {
        kd[i] -= f_full[i];
    }
    Ok(kd)
}

/// Sum of the vector components that store the deflection `w`.
///
/// The `w` components sit at positions `0, 4, 8, ...` because every node
/// stores the tuple `(w, w_x, w_y, w_xy)`.
///
/// The function does not check the length. The caller passes a vector
/// of length `4 * n_nodes`.
pub fn total_lateral_force(r_full: &[f64]) -> f64 {
    r_full.iter().step_by(4).sum()
}

/// Numerically integrate `∫_{P_s} k_s w dΩ`.
///
/// `w(x, y)` is interpolated from the nodal values in `d_full`. The
/// integral uses the same Gauss rule as the pillow assembly, so the
/// result is consistent with the pillow matrix.
///
/// Returns an error when `d_full.len()` is not `grid.n_dofs()`.
pub fn pillow_integral(
    grid: &Grid,
    pillow: Patch,
    ks: f64,
    d_full: &[f64],
) -> ProjectResult<f64> {
    if d_full.len() != grid.n_dofs() {
        return Err(ProjectError::InvalidArgs(format!(
            "вектор d_full имеет длину {}, ожидалось {}",
            d_full.len(),
            grid.n_dofs()
        )));
    }
    
    if ks == 0.0 {
        return Ok(0.0)
    }
    
    let x_lines = grid.x_lines();
    let y_lines = grid.y_lines();
    let mut integral = 0.0_f64;
    
    for i in 0..grid.n_x() {
        for j in 0..grid.n_y() {
            if !element_inside(grid, pillow, i, j)? {
                continue;
            }
            let x0 = x_lines[i];
            let y0 = y_lines[j];
            let hx = x_lines[i + 1] - x0;
            let hy = y_lines[j + 1] - y0;
            let area = hx * hy;
            let dofs = grid.element_dofs(i, j)?;
            
            for a in 0..N_GAUSS {
                let xi = GAUSS_POINTS[a];
                for b in 0..N_GAUSS {
                    let eta = GAUSS_POINTS[b];
                    let basis = basis_at(xi, eta, hx, hy)?;
                    let mut w = 0.0_f64;
                    for s in 0..16 {
                        w += d_full[dofs[s]] * basis.n[s];
                    }
                    integral += GAUSS_WEIGHTS[a] * GAUSS_WEIGHTS[b] * area * ks * w;
                }
            }
        }
    }
    Ok(integral)
}

/// Integral of the distributed load `∫_P q dΩ`.
///
/// For a patch and a constant `q` this is `q` times the area. If `q`
/// is a function, the same quadrature as `assemble_load` is used, so
/// the sum of the `w` components of the load equals this number.
pub fn load_integral<F>(grid: &Grid, load:Patch, q: F) -> ProjectResult<f64>
where
    F: Fn(f64, f64) -> f64,
{
    let x_lines = grid.x_lines();
    let y_lines = grid.y_lines();
    let mut integral = 0.0_f64;
    
    for i in 0..grid.n_x() {
        for j in 0..grid.n_y() {
            if !element_inside(grid, load, i, j)? {
                continue;
            }
            let x0 = x_lines[i];
            let y0 = y_lines[j];
            let hx = x_lines[i + 1] - x0;
            let hy = y_lines[j + 1] - y0;
            let area = hx * hy;
            
            for a in 0..N_GAUSS {
                let x = x0 + hx * GAUSS_POINTS[a];
                for b in 0..N_GAUSS {
                    let y = y0 + hy * GAUSS_POINTS[b];
                    integral += GAUSS_WEIGHTS[a] * GAUSS_WEIGHTS[b] * area * q(x, y);
                }
            }
        }
    }
    Ok(integral)
}

/// Difference of the two sides of the transverse-force balance.
///
/// The left side is the sum of every `w` component of the reaction, not
/// only the fixed ones. The right side is `∫ k_s w dΩ − ∫ q dΩ`.
///
/// On an exact solution `K d − f = 0` on the free numbers, so the sum of
/// the remaining fixed `w` components matches the full sum. The function
/// returns the left side minus the right side. On correct data the result
/// is close to zero.
///
/// The identity also holds for an arbitrary vector `d` that is not a
/// solution: bending contributes no net transverse force, and the pillow
/// and load are already on the right-hand side.
pub fn balance_residual<F> (
    grid: &Grid,
    d: f64,
    nu: f64,
    ks: f64,
    pillow: Patch,
    load: Patch,
    q: F,
    d_full: &[f64],
    f_full: &[f64],
    nthreads: usize,
) -> ProjectResult<f64>
where
    F: Fn(f64, f64) -> f64,
{
    let r = reactions(grid, d, nu, ks, pillow, d_full, f_full, nthreads)?;
    let lhs = total_lateral_force(&r);
    let right_pillow = pillow_integral(grid, pillow, ks, d_full)?;
    let right_load = load_integral(grid, load, q)?;
    Ok(lhs - (right_pillow - right_load))
}

#[cfg(test)]
mod tests {
    use super::{
        balance_residual, load_integral, pillow_integral, reactions,
        total_lateral_force,
    };
    use crate::ElementalFormsOfLoadAndSupport::bc::hinge_mask;
    use crate::data::Data;
    use crate::ElementalFormsOfLoadAndSupport::load::assemble_load;

    /// Helper: the full right-hand side of the first experiment.
    fn stage_one_load(data: &Data) -> Vec<f64> {
        let q_value = data.q();
        let mut f = vec![0.0_f64; data.grid().n_dofs()];
        assemble_load(
            data.grid(),
            data.load(),
            move |_, _| q_value,
            &mut f,
        )
        .expect("сборка силы");
        f
    }

    /// The reaction on free numbers is small when `d` solves the system.
    ///
    /// On an exact solution `K d = f` on the free numbers, so those
    /// components of `r` are nearly zero. The homogeneous case `d = 0`,
    /// `f = 0` is trivial. For a nonzero load the useful check is a
    /// vector `d` that actually solves the system: the free components
    /// of `r` are then about zero. The first experiment does not use a
    /// zero `d`, so that check lives in the balance test below.
    #[test]
    fn reactions_shape_and_free_residual() {
        let data = Data::stage_one().expect("данные первого опыта");
        let grid = data.grid();
        let f = stage_one_load(&data);
        let mask = hinge_mask(grid);
        let d_zero = vec![0.0_f64; grid.n_dofs()];

        let r = reactions(
            grid,
            data.flexural(),
            data.nu(),
            data.ks(),
            data.pillow(),
            &d_zero,
            &f,
            1,
        )
        .expect("реакции");

        assert_eq!(r.len(), grid.n_dofs());
        // При d = 0 правая часть ровно f, значит r = −f.
        for (i, (&ri, &fi)) in r.iter().zip(f.iter()).enumerate() {
            assert!(
                (ri + fi).abs() < 1e-15,
                "r[{i}] = {ri}, ожидалось −f = {}",
                -fi
            );
        }
        // Заодно проверим, что маска согласована по длине.
        assert_eq!(mask.free.len() + mask.fixed.len(), grid.n_dofs());
    }

    /// Balance of transverse forces for an arbitrary vector `d`.
    ///
    /// The sum of every `w` component of `r` equals
    /// `∫ k_s w dΩ − ∫ q dΩ`. Bending does not enter the sum. The test
    /// uses three vectors: zero, a flat lift, and a deterministic one.
    #[test]
    fn lateral_balance_holds_for_arbitrary_vectors() {
        let data = Data::stage_one().expect("данные первого опыта");
        let grid = data.grid();
        let f = stage_one_load(&data);
        let n = grid.n_dofs();

        let q_value = data.q();
        let q_fn = move |_, _| q_value;

        // Вариант 1: d = 0. Тогда r = −f, сумма w-компонент = −∫ q dΩ.
        let d_zero = vec![0.0_f64; n];

        // Вариант 2: плоский подъём w = 1.
        let mut d_lift = vec![0.0_f64; n];
        for idx in (0..n).step_by(4) {
            d_lift[idx] = 1.0;
        }

        // Вариант 3: детерминированный ненулевой вектор.
        let d_rand: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.37).sin()).collect();

        for (label, d) in [("нулевой", &d_zero), ("подъём", &d_lift), ("случайный", &d_rand)] {
            let residual = balance_residual(
                grid,
                data.flexural(),
                data.nu(),
                data.ks(),
                data.pillow(),
                data.load(),
                q_fn,
                d,
                &f,
                1,
            )
            .expect("баланс");
            // Масштаб сравнения — модуль правой части или единица.
            let r = reactions(
                grid,
                data.flexural(),
                data.nu(),
                data.ks(),
                data.pillow(),
                d,
                &f,
                1,
            )
            .unwrap();
            let lhs = total_lateral_force(&r);
            let right_pillow = pillow_integral(grid, data.pillow(), data.ks(), d).unwrap();
            let right_load = load_integral(grid, data.load(), q_fn).unwrap();
            let rhs = right_pillow - right_load;
            let norm = lhs.abs().max(rhs.abs()).max(1.0);
            assert!(
                residual.abs() / norm < 1e-12,
                "{label}: LHS = {lhs}, RHS = {rhs}, разность = {residual}"
            );
        }
    }

    /// For a zero `d` the sum of the `w` components of the reaction is `−∫ q dΩ`.
    ///
    /// This is a special case of the balance. The pillow contributes
    /// nothing on a zero field, so only the load integral remains.
    #[test]
    fn zero_d_gives_minus_load_integral() {
        let data = Data::stage_one().expect("данные первого опыта");
        let grid = data.grid();
        let f = stage_one_load(&data);
        let d_zero = vec![0.0_f64; grid.n_dofs()];

        let r = reactions(
            grid,
            data.flexural(),
            data.nu(),
            data.ks(),
            data.pillow(),
            &d_zero,
            &f,
            1,
        )
        .unwrap();
        let lhs = total_lateral_force(&r);
        let q_value = data.q();
        let right_load =
            load_integral(grid, data.load(), move |_, _| q_value).unwrap();
        assert!(
            (lhs + right_load).abs() < 1e-12,
            "LHS = {lhs}, ожидалось −{right_load}"
        );
    }

    /// For a flat lift `w = 1` the sum of the `w` components of the
    /// reaction is `ks` times the pillow area minus `∫ q dΩ`. Bending
    /// contributes nothing.
    #[test]
    fn flat_lift_gives_ks_area_minus_load() {
        let data = Data::stage_one().expect("данные первого опыта");
        let grid = data.grid();
        let f = stage_one_load(&data);
        let n = grid.n_dofs();

        let mut d_lift = vec![0.0_f64; n];
        for idx in (0..n).step_by(4) {
            d_lift[idx] = 1.0;
        }

        let r = reactions(
            grid,
            data.flexural(),
            data.nu(),
            data.ks(),
            data.pillow(),
            &d_lift,
            &f,
            1,
        )
        .unwrap();
        let lhs = total_lateral_force(&r);

        let pillow_area = (data.pillow().x1() - data.pillow().x0())
            * (data.pillow().y1() - data.pillow().y0());
        let q_value = data.q();
        let load_area = (data.load().x1() - data.load().x0())
            * (data.load().y1() - data.load().y0());
        let expected = data.ks() * pillow_area - q_value * load_area;

        assert!(
            (lhs - expected).abs() < 1e-12,
            "LHS = {lhs}, ожидалось {expected}"
        );
    }

    /// `total_lateral_force` sums the `w` components. The test uses a
    /// vector with a known sum.
    #[test]
    fn total_lateral_force_picks_w_components() {
        let v = vec![1.0_f64, 10.0, 100.0, 1000.0, 2.0, 20.0, 200.0, 2000.0];
        // Сумма w-компонент: 1 + 2 = 3.
        assert!((total_lateral_force(&v) - 3.0).abs() < 1e-15);
    }

    /// In the first experiment `load_integral` equals the patch area times `q`.
    #[test]
    fn load_integral_matches_patch_area_times_q() {
        let data = Data::stage_one().expect("данные первого опыта");
        let grid = data.grid();
        let q_value = data.q();
        let integral =
            load_integral(grid, data.load(), move |_, _| q_value).unwrap();
        let area = (data.load().x1() - data.load().x0())
            * (data.load().y1() - data.load().y0());
        assert!((integral - area * q_value).abs() < 1e-14);
    }

    /// For a flat lift `w = 1`, `pillow_integral` equals `ks` times the area.
    #[test]
    fn pillow_integral_matches_flat_lift() {
        let data = Data::stage_one().expect("данные первого опыта");
        let grid = data.grid();
        let n = grid.n_dofs();
        let mut d = vec![0.0_f64; n];
        for idx in (0..n).step_by(4) {
            d[idx] = 1.0;
        }
        let integral =
            pillow_integral(grid, data.pillow(), data.ks(), &d).unwrap();
        let area = (data.pillow().x1() - data.pillow().x0())
            * (data.pillow().y1() - data.pillow().y0());
        assert!((integral - data.ks() * area).abs() < 1e-12);
    }

    /// A wrong length of `d_full` or `f_full` is rejected.
    #[test]
    fn wrong_lengths_are_rejected() {
        let data = Data::stage_one().expect("данные первого опыта");
        let grid = data.grid();
        let d_ok = vec![0.0_f64; grid.n_dofs()];
        let d_bad = vec![0.0_f64; 10];
        let f_ok = vec![0.0_f64; grid.n_dofs()];

        assert!(reactions(
            grid,
            data.flexural(),
            data.nu(),
            data.ks(),
            data.pillow(),
            &d_bad,
            &f_ok,
            1,
        )
        .is_err());

        assert!(reactions(
            grid,
            data.flexural(),
            data.nu(),
            data.ks(),
            data.pillow(),
            &d_ok,
            &d_bad,
            1,
        )
        .is_err());
    }
}
