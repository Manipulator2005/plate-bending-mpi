//! Static bending of a hinged plate.
//!
//! The program reads a problem, assembles stiffness and load, solves the
//! reduced system and writes the deflection, moments and reactions.
//!
//! - [`grid`] — tensor grid of rectangles;
//! - [`data`] — material, pillow and loaded patch;
//! - [`BfsAndGeometry`] — Bogner–Fox–Schmit basis and bending stiffness;
//! - [`ElementalFormsOfLoadAndSupport`] — load, pillow, hinge and assembly;
//! - [`ReductionAndSolution`] — conjugate gradients and moments;
//! - [`solver`] — one static solve;
//! - [`io`] — reading the problem and writing the result;
//! - [`cli`] — command-line arguments.

#[allow(non_snake_case)]
pub mod BfsAndGeometry;
#[allow(non_snake_case)]
pub mod ElementalFormsOfLoadAndSupport;
#[allow(non_snake_case)]
pub mod ReductionAndSolution;
pub mod cli;
pub mod data;
pub mod errors;
pub mod grid;
pub mod io;
pub mod solver;

use cli::Config;
use errors::ProjectResult;
use io::{StageOneResult, load_input, write_stage_one};
use solver::solve;

/// run(config) -> Result<(), ProjectError>
///
/// Read one static problem, solve it and write the stage-one result.
///
/// # Arguments
/// - `config.input_path`: Text problem or a `.pmf` grid.
/// - `config.output_path`: Text result. `None` writes to standard output.
/// - `config.threads`: Number of worker threads passed to the solver.
///
/// # Description
/// The input is converted to dimensionless data. `solve` computes the
/// hinge displacement, the element-center moments and the reactions.
/// The same text layout is then written to the selected output.
///
/// # Returns
/// - `()`: The result has been written. An error is returned when the
///   input cannot be read or the solve fails.
///
/// # Example
/// ```
/// use plate_bending::cli::Config;
/// use plate_bending::run;
///
/// let dir = std::env::temp_dir().join("plate-bending-doc-run");
/// std::fs::create_dir_all(&dir).unwrap();
/// let input_path = dir.join("input.txt");
/// let output_path = dir.join("result.txt");
/// std::fs::write(
///     &input_path,
///     "x 0 1\ny 0 1\nD 1\nnu 0.3\npillow 0 1 0 1\nks 0\nload 0 1 0 1\nq 1\n",
/// )
/// .unwrap();
/// run(&Config {
///     input_path,
///     output_path: Some(output_path.clone()),
///     threads: 1,
/// })
/// .unwrap();
/// assert!(std::fs::read_to_string(&output_path).unwrap().contains("x 0 1"));
/// std::fs::remove_dir_all(&dir).unwrap();
/// ```
pub fn run(config: &Config) -> ProjectResult<()> {
    let input = load_input(&config.input_path)?;
    let solution = solve(&input.data, config.threads)?;
    let result = StageOneResult {
        input: &input,
        displacement: &solution.displacement,
        moments: &solution.moments,
        reactions: &solution.reactions,
        residual: solution.residual,
        seconds: solution.seconds,
    };
    write_stage_one(config.output_path.as_deref(), &result)
}

#[cfg(test)]
mod tests {
    use super::run;
    use crate::cli::Config;

    const STAGE_ONE: &str = "\
x 0 0.2 0.5 0.8 1
y 0 0.25 0.5 0.75 1
D 1
nu 0.3
pillow 0.2 0.8 0.25 0.75
ks 10
load 0.2 0.5 0.5 0.75
q 1
";

    #[test]
    fn run_reads_the_problem_and_writes_the_result_file() {
        let dir = std::env::temp_dir().join(format!("plate-bending-run-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let input_path = dir.join("input.txt");
        let output_path = dir.join("result.txt");
        std::fs::write(&input_path, STAGE_ONE).unwrap();

        let config = Config {
            input_path,
            output_path: Some(output_path.clone()),
            threads: 2,
        };
        run(&config).unwrap();

        let text = std::fs::read_to_string(&output_path).unwrap();
        assert!(text.contains("x 0 0.2 0.5 0.8 1"), "{text}");
        assert!(text.lines().count() > 25, "{text}");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn run_reports_a_missing_input_file() {
        let config = Config {
            input_path: std::env::temp_dir().join("plate-bending-no-such-input.txt"),
            output_path: None,
            threads: 1,
        };
        assert!(run(&config).is_err());
    }
}
