//! Два шага Ньюмарка и продолжение с контрольной точки после одного шага.

use std::fs;
use std::path::Path;

use plate_bending::DistributedOperatorsAndCheckpoint::read_checkpoint;
use plate_bending::cli::vibrations::Config;
use plate_bending::data::Data;
use plate_bending::errors::ProjectResult;
use plate_bending::io::load_input;
use plate_bending::mpi::{Context, FileMode, with_file};
use plate_bending::solver::Segment;
use plate_bending::{Report, Stage, run};

const PROBLEM: &str = "\
x 0 0.2 0.5 0.8 1
y 0 0.25 0.5 0.75 1
D 1
nu 0.3
pillow 0.2 0.8 0.25 0.75
ks 10
load 0.2 0.5 0.5 0.75
q 1
";

fn config(dir: &Path, steps: u64, resume: bool) -> Config {
    Config {
        input_path: dir.join("input.txt"),
        output_path: Some(dir.join(format!("out-{steps}-{resume}.txt"))),
        checkpoint: Some(dir.join("state.bin")),
        resume,
        threads: 1,
        tau: 0.2,
        time_end: 0.4,
        steps: Some(steps),
    }
}

/// Та же вязкость, что у запуска: без неё контрольная сумма постановки не сойдётся.
fn with_viscosity(data: &Data) -> ProjectResult<Data> {
    let grid = data.grid().clone();
    let lx = grid.lx();
    Data::new(
        grid,
        data.flexural(),
        data.nu(),
        data.density(),
        [
            data.pillow().x0(),
            data.pillow().x1(),
            data.pillow().y0(),
            data.pillow().y1(),
        ],
        data.ks(),
        [
            data.load().x0(),
            data.load().x1(),
            data.load().y0(),
            data.load().y1(),
        ],
        data.q(),
        move |x, _| 0.02 * (1.0 + x / lx),
    )
}

fn vibrate(ctx: &Context, config: &Config) -> Segment {
    match run(Stage::Vibration(ctx, config)).unwrap() {
        Report::Vibration(segment) => segment,
        Report::Bending => panic!("запуск колебаний вернул статику"),
    }
}

#[test]
fn one_step_then_resume_matches_two_steps() {
    let ctx = Context::initialize().expect("MPI");
    if ctx.size() != 1 {
        return;
    }
    let dir = std::env::temp_dir().join(format!("plate-vibration-{}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    fs::write(dir.join("input.txt"), PROBLEM).unwrap();

    let direct = vibrate(&ctx, &config(&dir, 2, false));
    assert_eq!(direct.completed_steps, 2);
    assert_eq!(direct.energy_start, 0.0);
    assert!(direct.energy_end > 0.0);
    assert!(direct.work.is_finite() && direct.loss.is_finite());
    assert!(direct.center_w.is_finite());
    assert!(direct.last_residual < 1e-6, "{}", direct.last_residual);
    let saved = fs::read(dir.join("state.bin")).unwrap();

    vibrate(&ctx, &config(&dir, 1, false));
    let resumed = vibrate(&ctx, &config(&dir, 1, true));
    assert_eq!(resumed.completed_steps, 2);
    assert!(resumed.energy_start > 0.0);
    assert_eq!(resumed.energy_end, direct.energy_end);
    assert!(resumed.work.is_finite() && resumed.loss.is_finite());
    assert!(resumed.center_w.is_finite());
    assert_eq!(fs::read(dir.join("state.bin")).unwrap(), saved);

    let data = with_viscosity(&load_input(&dir.join("input.txt")).unwrap().data).unwrap();
    let grid = data.grid();
    let state = with_file(&ctx, &dir.join("state.bin"), FileMode::Read, |file| {
        read_checkpoint(&ctx, file, &data).unwrap()
    });
    let nx = grid.x_lines().len();
    let ny = grid.y_lines().len();
    for j in 0..ny {
        for i in 0..nx {
            let [w, wx, wy, _] = grid.node_dofs(i, j).unwrap();
            let on_left_or_right = i == 0 || i + 1 == nx;
            let on_bottom_or_top = j == 0 || j + 1 == ny;
            if on_left_or_right || on_bottom_or_top {
                assert!(state.deflection[w].abs() < 1e-8, "w {i} {j}");
            }
            if on_bottom_or_top {
                assert!(state.deflection[wx].abs() < 1e-8, "wx {i} {j}");
            }
            if on_left_or_right {
                assert!(state.deflection[wy].abs() < 1e-8, "wy {i} {j}");
            }
        }
    }
    fs::remove_dir_all(&dir).unwrap();
}
