//! Статический изгиб шарнирно опёртой пластины.
//!
//! Программа читает постановку, собирает жёсткость и нагрузку, решает
//! укороченную систему и записывает прогиб, моменты и реакции.
//!
//! - [`grid`] — тензорная сетка из прямоугольников;
//! - [`data`] — материал, подушка и площадка нагрузки;
//! - [`BfsAndGeometry`] — базис Богонера–Фокса–Шмита и изгибная жёсткость;
//! - [`ElementalFormsOfLoadAndSupport`] — нагрузка, подушка, шарнир и сборка;
//! - [`ReductionAndSolution`] — метод сопряжённых градиентов и моменты;
//! - [`DistributedOperatorsAndCheckpoint`] — полосы MPI, операторы и точка;
//! - [`solver`] — одно статическое решение;
//! - [`io`] — чтение постановки и запись результата;
//! - [`cli`] — аргументы командной строки;
//! - [`mpi`] — обёртки MPI и контрольная точка.

#[allow(non_snake_case)]
pub mod BfsAndGeometry;
#[allow(non_snake_case)]
pub mod ElementalFormsOfLoadAndSupport;
#[allow(non_snake_case)]
pub mod ReductionAndSolution;
#[allow(non_snake_case)]
pub mod DistributedOperatorsAndCheckpoint;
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

/// run(config) -> Result<(), ProjectError>
///
/// Прочитать одну статическую задачу, решить её и записать результат первого этапа.
///
/// # Arguments
/// - `config.input_path`: текстовая постановка или сетка `.pmf`.
/// - `config.output_path`: текстовый результат. `None` пишет в стандартный вывод.
/// - `config.threads`: число рабочих потоков, которое передаётся решателю.
///
/// # Description
/// Вход переводится в безразмерные данные. `solve` считает прогиб при шарнире,
/// моменты в центрах элементов и реакции. Тот же текст записывается в выбранный выход.
///
/// # Returns
/// - `()`: результат записан. Ошибка возвращается, если вход не читается или решение не удалось.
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
