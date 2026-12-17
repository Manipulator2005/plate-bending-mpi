//! Первый точный опыт: без подушки, постоянные `D` и `nu`,
//! \(w_* = \sin(\pi x/L_x)\sin(\pi y/L_y)\), \(q = D\pi^4(L_x^{-2}+L_y^{-2})^2 w_*\).
//! Для \(w_*\) шарнир выполнен. Численное решение сравнивается с ним на
//! последовательности равномерных сеток: ошибка \(L^2\) у \(w\) и моменты в центрах элементов.

use std::f64::consts::PI;

use plate_bending::BfsAndGeometry::bfs::{GAUSS_POINTS, GAUSS_WEIGHTS, basis_at};
use plate_bending::ElementalFormsOfLoadAndSupport::bc::hinge_mask;
use plate_bending::ElementalFormsOfLoadAndSupport::free::{apply_free, free_diagonal, reduced_rhs};
use plate_bending::ElementalFormsOfLoadAndSupport::load::assemble_load;
use plate_bending::ElementalFormsOfLoadAndSupport::operator::Stiffness;
use plate_bending::ReductionAndSolution::moments::{BFSbasis, ElementPoint};
use plate_bending::ReductionAndSolution::pcg::pcg_solve;
use plate_bending::data::Bending;
use plate_bending::data::{Data, ProblemParameters};
use plate_bending::grid::Grid;

const D: f64 = 1.3;
const NU: f64 = 0.3;
const LX: f64 = 1.0;
const LY: f64 = 1.5;

fn exact_w(x: f64, y: f64) -> f64 {
    (PI * x / LX).sin() * (PI * y / LY).sin()
}

/// \((M_x, M_y, M_{xy}) = -Q\,b(w_*)\) для точного поля.
fn exact_moments(x: f64, y: f64) -> [f64; 3] {
    let (ax, ay) = (PI / LX, PI / LY);
    let w = exact_w(x, y);
    let wxy = ax * ay * (ax * x).cos() * (ay * y).cos();
    [
        D * (ax * ax + NU * ay * ay) * w,
        D * (NU * ax * ax + ay * ay) * w,
        -D * (1.0 - NU) * wxy,
    ]
}

fn load(x: f64, y: f64) -> f64 {
    D * PI.powi(4) * (LX.powi(-2) + LY.powi(-2)).powi(2) * exact_w(x, y)
}

struct Errors {
    l2: f64,
    moments: f64,
}

fn lines(length: f64, n: usize) -> Vec<f64> {
    (0..=n).map(|k| length * k as f64 / n as f64).collect()
}

fn solve_on_uniform_mesh(n: usize, nthreads: usize) -> Errors {
    let grid = Grid::new(&lines(LX, n), &lines(LY, n)).unwrap();
    let whole = [0.0, LX, 0.0, LY];
    let data = Data::new(
        grid,
        ProblemParameters {
            bending: Bending {
                flexural: D,
                nu: NU,
            },
            density: 1.0,
            pillow: whole,
            ks: 0.0,
            load: whole,
            q: 1.0,
        },
        |_, _| 0.0,
    )
    .unwrap();
    let grid = data.grid();
    let patch = data.load();
    let stiffness = Stiffness::from_data(&data);

    let mask = hinge_mask(grid);
    let mut f_full = vec![0.0; grid.n_dofs()];
    assemble_load(grid, patch, load, &mut f_full).unwrap();
    let rhs = reduced_rhs(grid, stiffness, &mask, &f_full, nthreads).unwrap();
    let diag = free_diagonal(grid, stiffness, &mask, nthreads).unwrap();

    let mut x = vec![0.0; mask.free.len()];
    pcg_solve(
        &|r, z| {
            for (zi, (&ri, &ai)) in z.iter_mut().zip(r.iter().zip(&diag)) {
                *zi = ri / ai;
            }
            Ok(())
        },
        &|v, out| apply_free(grid, stiffness, &mask, v, out, nthreads),
        &mut x,
        &rhs,
        nthreads,
    )
    .unwrap();
    let displacement = mask.expand(&x).unwrap();

    let moments = BFSbasis::new();
    let mut l2 = 0.0;
    let mut moment_error: f64 = 0.0;
    let mut moment_scale: f64 = 0.0;
    for j in 0..grid.n_y() {
        for i in 0..grid.n_x() {
            let (hx, hy) = (grid.h_xi(i).unwrap(), grid.h_yi(j).unwrap());
            let (x0, y0) = (grid.x_lines()[i], grid.y_lines()[j]);
            let dofs = grid.element_dofs(i, j).unwrap();
            let local: Vec<f64> = dofs.iter().map(|&k| displacement[k]).collect();

            for (&xi, &wa) in GAUSS_POINTS.iter().zip(&GAUSS_WEIGHTS) {
                for (&eta, &wb) in GAUSS_POINTS.iter().zip(&GAUSS_WEIGHTS) {
                    let basis = basis_at(xi, eta, hx, hy).unwrap();
                    let wh: f64 = local.iter().zip(&basis.n).map(|(u, n)| u * n).sum();
                    let diff = wh - exact_w(x0 + hx * xi, y0 + hy * eta);
                    l2 += wa * wb * hx * hy * diff * diff;
                }
            }

            let got = moments
                .get_moments(
                    &local,
                    ElementPoint {
                        hx,
                        hy,
                        xi: 0.5,
                        eta: 0.5,
                    },
                    Bending {
                        flexural: D,
                        nu: NU,
                    },
                )
                .unwrap();
            let want = exact_moments(x0 + 0.5 * hx, y0 + 0.5 * hy);
            for (g, w) in got.iter().zip(&want) {
                moment_error = moment_error.max((g - w).abs());
                moment_scale = moment_scale.max(w.abs());
            }
        }
    }
    Errors {
        l2: l2.sqrt(),
        moments: moment_error / moment_scale,
    }
}

fn rate(coarse: f64, fine: f64) -> f64 {
    (coarse / fine).log2()
}

#[test]
fn errors_fall_with_the_expected_order_on_refined_meshes() {
    let sizes = [2, 4, 8, 16];
    let errors: Vec<Errors> = sizes.iter().map(|&n| solve_on_uniform_mesh(n, 2)).collect();

    println!("  n | L2 error of w | rate | max moment error (relative) | rate");
    for (k, (n, e)) in sizes.iter().zip(&errors).enumerate() {
        let (r_w, r_m) = if k == 0 {
            (f64::NAN, f64::NAN)
        } else {
            (
                rate(errors[k - 1].l2, e.l2),
                rate(errors[k - 1].moments, e.moments),
            )
        };
        println!(
            "{n:3} | {:13.6e} | {r_w:4.2} | {:27.6e} | {r_m:4.2}",
            e.l2, e.moments
        );
    }

    for pair in errors.windows(2) {
        assert!(pair[1].l2 < pair[0].l2);
        assert!(pair[1].moments < pair[0].moments);
    }
    let last = errors.len() - 1;
    assert!(
        rate(errors[last - 1].l2, errors[last].l2) > 3.5,
        "w converges with order 4 in the L2 norm"
    );
    assert!(
        rate(errors[last - 1].moments, errors[last].moments) > 1.8,
        "moments at element centers converge with order 2"
    );
    assert!(errors[last].l2 < 1e-5, "L2 error {}", errors[last].l2);
}

#[test]
fn one_and_several_threads_give_the_same_errors() {
    let one = solve_on_uniform_mesh(8, 1);
    let many = solve_on_uniform_mesh(8, 4);
    assert!((one.l2 - many.l2).abs() / one.l2 < 1e-6);
    assert!((one.moments - many.moments).abs() / one.moments < 1e-6);
}
