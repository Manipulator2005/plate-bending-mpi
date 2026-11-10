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
pub mod mpi;
pub mod solver;

use cli::Config;
use errors::ProjectResult;
use io::{StageOneResult, load_input, write_stage_one};
use solver::solve;

/// Run stage one: read the problem, solve it and write the result.
///
/// The input is read from `config.input_path` and made dimensionless.
/// The result goes to `config.output_path`, or to standard output when there is none.
/// `config.threads` is passed to the solver.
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
