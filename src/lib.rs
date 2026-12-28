//! Статический изгиб и колебания шарнирно опёртой пластины.
//!
//! [`run`] выбирает этап. [`Stage::Bending`] читает постановку, решает статику
//! и записывает прогиб, моменты и реакции. [`Stage::Vibration`] продвигает
//! схему Ньюмарка на полосах MPI и при необходимости пишет контрольную точку.
//!
//! - [`grid`] — тензорная сетка из прямоугольников;
//! - [`data`] — материал, подушка и площадка нагрузки;
//! - [`BfsAndGeometry`] — базис Богонера–Фокса–Шмита и изгибная жёсткость;
//! - [`ElementalFormsOfLoadAndSupport`] — нагрузка, подушка, шарнир и сборка;
//! - [`ReductionAndSolution`] — метод сопряжённых градиентов и моменты;
//! - [`ViscousFormAndNuma`] — вязкая форма, распределённый изгиб и геометрия INMOST;
//! - [`DistributedOperatorsAndCheckpoint`] — полосы MPI, операторы и точка;
//! - [`solver`] — статическое решение, система на полосе, диагональ Якоби, цикл по времени и отчёт;
//! - [`tmp`] — временные формы и шаг Ньюмарка до согласования интерфейсов;
//! - [`io`] — чтение постановки и запись результата;
//! - [`cli`] — аргументы командной строки обоих этапов;
//! - [`mpi`] — обёртки MPI и контрольная точка.

#[allow(non_snake_case)]
pub mod BfsAndGeometry;
#[allow(non_snake_case)]
pub mod DistributedOperatorsAndCheckpoint;
#[allow(non_snake_case)]
pub mod ElementalFormsOfLoadAndSupport;
#[allow(non_snake_case)]
pub mod ReductionAndSolution;
#[allow(non_snake_case)]
pub mod ViscousFormAndNuma;
pub mod cli;
pub mod data;
pub mod errors;
pub mod grid;
pub mod io;
pub mod mpi;
pub mod parallel;
pub mod solver;
pub mod tmp;

use cli::bending::Config;
use errors::ProjectResult;
use io::{StageOneResult, load_input, write_stage_one};
use mpi::Context;
use solver::solve;

/// Какой расчёт запускать.
pub enum Stage<'a> {
    /// Статический изгиб. Контекст MPI не нужен.
    Bending(&'a Config),
    /// Колебания. Все ранги передают одну и ту же среду MPI.
    Vibration(&'a Context, &'a cli::vibrations::Config),
}

/// Что вернул [`run`].
pub enum Report {
    /// Статический результат уже записан.
    Bending,
    /// Итог отрезка колебаний.
    Vibration(solver::Segment),
}

/// run(stage) -> Result<Report, ProjectError>
///
/// Запустить выбранный этап.
///
/// # Arguments
/// - `Stage::Bending`: пути и число потоков статического расчёта.
/// - `Stage::Vibration`: среда MPI и параметры схемы Ньюмарка.
///   Все ранги входят в этот вариант вместе.
///
/// # Description
/// Статика переводит вход в безразмерные данные, считает прогиб при шарнире,
/// моменты в центрах элементов и реакции, затем записывает тот же текст.
/// Колебания начинают с нулевых прогиба и скорости. Ускорение берётся из
/// `M a_0 = f(0)`. При продолжении поля читаются из контрольной точки, а
/// работа и потери отрезка снова нулевые. Каждый шаг считает прогноз, систему
/// `M + τ/2 C + τ²/4 K` и коррекцию. Отчёт пишет ранг 0. Если путь
/// контрольной точки задан, `d`, `v` и `a` записываются в конце запуска.
///
/// # Returns
/// - `Report::Bending`: статический результат записан.
/// - `Report::Vibration`: пройденные шаги, энергии концов отрезка, работа,
///   потери, прогиб в центральном узле и невязка последнего линейного решения.
///
/// # Example
/// ```
/// use plate_bending::cli::bending::Config;
/// use plate_bending::{Stage, run};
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
/// run(Stage::Bending(&Config {
///     input_path,
///     output_path: Some(output_path.clone()),
///     threads: 1,
/// }))
/// .unwrap();
/// assert!(std::fs::read_to_string(&output_path).unwrap().contains("x 0 1"));
/// std::fs::remove_dir_all(&dir).unwrap();
/// ```
/// ```
/// use plate_bending::mpi::Context;
/// use plate_bending::cli::vibrations::Config;
/// use plate_bending::{Report, Stage, run};
///
/// let ctx = Context::initialize().expect("MPI");
/// if ctx.size() != 1 {
///     return;
/// }
/// let dir = std::env::temp_dir().join("plate-bending-doc-vibration");
/// std::fs::create_dir_all(&dir).unwrap();
/// let input_path = dir.join("input.txt");
/// let output_path = dir.join("out.txt");
/// std::fs::write(
///     &input_path,
///     "x 0 0.2 0.5 0.8 1\ny 0 0.25 0.5 0.75 1\nD 1\nnu 0.3\npillow 0.2 0.8 0.25 0.75\nks 10\nload 0.2 0.5 0.5 0.75\nq 1\n",
/// )
/// .unwrap();
/// let report = run(Stage::Vibration(
///     &ctx,
///     &Config {
///         input_path,
///         output_path: Some(output_path.clone()),
///         checkpoint: None,
///         resume: false,
///         threads: 1,
///         tau: 0.2,
///         time_end: 0.2,
///         steps: Some(1),
///     },
/// ))
/// .unwrap();
/// let Report::Vibration(segment) = report else {
///     panic!("ожидались колебания");
/// };
/// assert_eq!(segment.completed_steps, 1);
/// assert!(std::fs::read_to_string(&output_path).unwrap().contains("segment"));
/// std::fs::remove_dir_all(&dir).unwrap();
/// ```
pub fn run(stage: Stage<'_>) -> ProjectResult<Report> {
    match stage {
        Stage::Bending(config) => {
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
            write_stage_one(config.output_path.as_deref(), &result)?;
            Ok(Report::Bending)
        }
        Stage::Vibration(ctx, config) => Ok(Report::Vibration(solver::execute(ctx, config)?)),
    }
}

#[cfg(test)]
mod tests {
    use super::{Stage, run};
    use crate::cli::bending::Config;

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
        run(Stage::Bending(&config)).unwrap();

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
        assert!(run(Stage::Bending(&config)).is_err());
    }
}
