//! Статическое решение первого безразмерного примера, `Data::stage_one`.

use plate_bending::ElementalFormsOfLoadAndSupport::reactions::{
    load_integral, pillow_integral, total_lateral_force,
};
use plate_bending::data::Data;
use plate_bending::solver::solve;

#[test]
fn stage_one_example() {
    let data = Data::stage_one().unwrap();
    let grid = data.grid();

    assert_eq!(grid.x_lines(), &[0.0, 0.2, 0.5, 0.8, 1.0]);
    assert_eq!(grid.y_lines(), &[0.0, 0.25, 0.5, 0.75, 1.0]);
    assert_eq!(grid.lx(), 1.0);
    assert_eq!(grid.ly(), 1.0);
    assert_eq!(data.flexural(), 1.0);
    assert_eq!(data.nu(), 0.3);
    assert_eq!(data.density(), 1.0);
    assert_eq!(data.ks(), 10.0);
    assert_eq!(data.q(), 1.0);
    assert_eq!(
        (
            data.pillow().x0(),
            data.pillow().x1(),
            data.pillow().y0(),
            data.pillow().y1()
        ),
        (0.2, 0.8, 0.25, 0.75)
    );
    assert_eq!(
        (
            data.load().x0(),
            data.load().x1(),
            data.load().y0(),
            data.load().y1()
        ),
        (0.2, 0.5, 0.5, 0.75)
    );

    let solution = solve(&data, 1).unwrap();
    assert_eq!(solution.displacement.len(), grid.n_dofs());
    assert_eq!(solution.reactions.len(), grid.n_dofs());
    assert_eq!(solution.moments.len(), grid.n_x() * grid.n_y());
    assert!(solution.residual < 1e-8, "residual {}", solution.residual);
    assert!(solution.seconds >= 0.0);
    assert!(solution.iterations > 0);
    assert!(
        solution
            .moments
            .iter()
            .flatten()
            .all(|value| value.is_finite())
    );

    let nx = grid.x_lines().len();
    let ny = grid.y_lines().len();
    for j in 0..ny {
        for i in 0..nx {
            let [w, wx, wy, _] = grid.node_dofs(i, j).unwrap();
            let on_left_or_right = i == 0 || i + 1 == nx;
            let on_bottom_or_top = j == 0 || j + 1 == ny;
            if on_left_or_right || on_bottom_or_top {
                assert!(solution.displacement[w].abs() < 1e-14);
            }
            if on_bottom_or_top {
                assert!(solution.displacement[wx].abs() < 1e-14);
            }
            if on_left_or_right {
                assert!(solution.displacement[wy].abs() < 1e-14);
            }
        }
    }

    let center = grid.node_dofs(2, 2).unwrap()[0];
    assert!(solution.displacement[center] > 0.0);

    let q = data.q();
    let pillow = pillow_integral(grid, data.pillow(), data.ks(), &solution.displacement).unwrap();
    let load = load_integral(grid, data.load(), move |_, _| q).unwrap();
    let imbalance = total_lateral_force(&solution.reactions) - (pillow - load);
    assert!(imbalance.abs() < 1e-8, "force balance residual {imbalance}");

    let many = solve(&data, 4).unwrap();
    let scale = solution
        .displacement
        .iter()
        .chain(many.displacement.iter())
        .map(|value| value.abs())
        .fold(1.0, f64::max);
    for (i, (left, right)) in solution
        .displacement
        .iter()
        .zip(&many.displacement)
        .enumerate()
    {
        assert!(
            (left - right).abs() / scale < 1e-7,
            "dof {i}: {left} vs {right}"
        );
    }
    assert!(many.residual < 1e-8);
}
