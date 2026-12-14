//! Параметры командной строки программы второго этапа.
//!
//! Программа читает один входной файл. Отчёт идёт в файл `--output`
//! или в стандартный вывод, если `--output` не задан. Шаг по времени
//! и время окончания имеют значения по умолчанию. Число рабочих потоков
//! необязательно и по умолчанию равно числу доступных ядер.

use std::ffi::OsString;
use std::path::PathBuf;
use std::thread;

use clap::error::ErrorKind;
use clap::{Arg, ArgAction, Command, value_parser};

use crate::errors::{ProjectError, ProjectResult};

const INPUT: &str = "input";
const OUTPUT: &str = "output";
const CHECKPOINT: &str = "checkpoint";
const RESUME: &str = "resume";
const TAU: &str = "tau";
const TIME: &str = "time";
const STEPS: &str = "steps";
const THREADS: &str = "threads";

/// Параметры одного запуска колебаний, как они заданы в командной строке.
#[derive(Debug, Clone, PartialEq)]
pub struct Config {
    /// Текстовая постановка или сетка `.pmf`.
    pub input_path: PathBuf,
    /// Файл отчёта по шагам. `None` пишет в стандартный вывод.
    pub output_path: Option<PathBuf>,
    /// Куда записать `d`, `v`, `a` в конце запуска.
    pub checkpoint: Option<PathBuf>,
    /// Продолжить с контрольной точки. Работа и потери нового отрезка начинаются с нуля.
    pub resume: bool,
    /// Число потоков локальных операций. Не меньше 1.
    pub threads: usize,
    /// Шаг по времени.
    pub tau: f64,
    /// Время окончания счёта.
    pub time_end: f64,
    /// Сколько новых шагов сделать в этом запуске. `None` идёт до `time_end`.
    pub steps: Option<u64>,
}

impl Config {
    /// Разбирает аргументы процесса через `clap`.
    ///
    /// Итератор начинается с имени программы, как у [`std::env::args`].
    /// `--help` и `--version` печатают свой текст и завершают процесс без ошибки.
    ///
    /// # Errors
    ///
    /// Возвращает [`ProjectError::InvalidArgs`], если параметр пропущен, повторён
    /// или неизвестен, если продолжение задано без `--checkpoint`,
    /// и если число потоков не является положительным целым.
    pub fn from_args<I, S>(args: I) -> ProjectResult<Self>
    where
        I: IntoIterator<Item = S>,
        S: Into<OsString> + Clone,
    {
        let matches = match command().try_get_matches_from(args) {
            Ok(matches) => matches,
            Err(err)
                if matches!(
                    err.kind(),
                    ErrorKind::DisplayHelp | ErrorKind::DisplayVersion
                ) =>
            {
                err.exit()
            }
            Err(err) => return Err(ProjectError::InvalidArgs(err.to_string())),
        };
        let resume = matches.get_flag(RESUME);
        let checkpoint = matches.get_one::<PathBuf>(CHECKPOINT).cloned();
        if resume && checkpoint.is_none() {
            return Err(ProjectError::InvalidArgs(
                "для продолжения нужен --checkpoint".into(),
            ));
        }
        Ok(Self {
            input_path: input_path(&matches)?,
            output_path: matches.get_one::<PathBuf>(OUTPUT).cloned(),
            checkpoint,
            resume,
            threads: threads(&matches)?,
            tau: *matches.get_one::<f64>(TAU).expect("tau имеет значение"),
            time_end: *matches.get_one::<f64>(TIME).expect("time имеет значение"),
            steps: matches.get_one::<u64>(STEPS).copied(),
        })
    }
}

/// Описание командной строки для `clap`.
fn command() -> Command {
    Command::new("plate-vibration")
        .about("Колебания пластины, схема Ньюмарка (второй этап)")
        .version(env!("CARGO_PKG_VERSION"))
        .arg(
            Arg::new(INPUT)
                .long(INPUT)
                .value_name("PATH")
                .required(true)
                .value_parser(value_parser!(PathBuf))
                .help("Входной файл постановки"),
        )
        .arg(
            Arg::new(OUTPUT)
                .long(OUTPUT)
                .value_name("PATH")
                .value_parser(value_parser!(PathBuf))
                .help("Файл отчёта по шагам [по умолчанию: стандартный вывод]"),
        )
        .arg(
            Arg::new(CHECKPOINT)
                .long(CHECKPOINT)
                .value_name("PATH")
                .value_parser(value_parser!(PathBuf))
                .help("Куда записать d, v, a в конце запуска"),
        )
        .arg(
            Arg::new(RESUME)
                .long(RESUME)
                .action(ArgAction::SetTrue)
                .help("Продолжить с контрольной точки; работа и потери отрезка с нуля"),
        )
        .arg(
            Arg::new(TAU)
                .long(TAU)
                .value_name("TAU")
                .default_value("0.01")
                .value_parser(value_parser!(f64))
                .help("Шаг по времени"),
        )
        .arg(
            Arg::new(TIME)
                .long(TIME)
                .value_name("T")
                .default_value("2")
                .value_parser(value_parser!(f64))
                .help("Время окончания счёта"),
        )
        .arg(
            Arg::new(STEPS)
                .long(STEPS)
                .value_name("N")
                .value_parser(value_parser!(u64))
                .help("Сколько новых шагов сделать в этом запуске"),
        )
        .arg(
            Arg::new(THREADS)
                .long(THREADS)
                .value_name("N")
                .value_parser(value_parser!(u64).range(1..))
                .help("Число рабочих потоков [по умолчанию: доступные ядра]"),
        )
}

/// Путь входа; `clap` уже проверил, что он задан.
fn input_path(matches: &clap::ArgMatches) -> ProjectResult<PathBuf> {
    matches
        .get_one::<PathBuf>(INPUT)
        .cloned()
        .ok_or_else(|| ProjectError::InvalidArgs(format!("missing --{INPUT}")))
}

/// Запрошенное число потоков или число доступных ядер.
fn threads(matches: &clap::ArgMatches) -> ProjectResult<usize> {
    match matches.get_one::<u64>(THREADS) {
        Some(&count) => usize::try_from(count)
            .map_err(|_| ProjectError::InvalidArgs(format!("--{THREADS} is too large: {count}"))),
        None => Ok(thread::available_parallelism().map_or(1, |cores| cores.get())),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(args: &[&str]) -> ProjectResult<Config> {
        Config::from_args(args.iter().copied())
    }

    #[test]
    fn reads_the_vibration_options() {
        let config = parse(&[
            "plate-vibration",
            "--input",
            "in.txt",
            "--output",
            "out.txt",
            "--checkpoint",
            "state.bin",
            "--resume",
            "--tau",
            "0.2",
            "--time",
            "0.4",
            "--steps",
            "3",
            "--threads",
            "4",
        ])
        .unwrap();
        assert_eq!(config.input_path, PathBuf::from("in.txt"));
        assert_eq!(config.output_path, Some(PathBuf::from("out.txt")));
        assert_eq!(config.checkpoint, Some(PathBuf::from("state.bin")));
        assert!(config.resume);
        assert_eq!(config.threads, 4);
        assert_eq!(config.tau, 0.2);
        assert_eq!(config.time_end, 0.4);
        assert_eq!(config.steps, Some(3));
    }

    #[test]
    fn defaults_leave_the_report_on_standard_output() {
        let config = parse(&["plate-vibration", "--input", "in.txt"]).unwrap();
        assert_eq!(config.output_path, None);
        assert_eq!(config.checkpoint, None);
        assert!(!config.resume);
        assert_eq!(config.tau, 0.01);
        assert_eq!(config.time_end, 2.0);
        assert_eq!(config.steps, None);
        assert!(config.threads >= 1);
    }

    #[test]
    fn input_path_is_required() {
        assert!(matches!(
            parse(&["plate-vibration"]),
            Err(ProjectError::InvalidArgs(_))
        ));
    }

    #[test]
    fn resume_requires_a_checkpoint() {
        let result = parse(&["plate-vibration", "--input", "in.txt", "--resume"]);
        assert!(matches!(result, Err(ProjectError::InvalidArgs(_))));
    }

    #[test]
    fn rejects_zero_threads_and_unknown_options() {
        assert!(matches!(
            parse(&["plate-vibration", "--input", "in.txt", "--threads", "0"]),
            Err(ProjectError::InvalidArgs(_))
        ));
        assert!(matches!(
            parse(&["plate-vibration", "--input", "in.txt", "--verbose"]),
            Err(ProjectError::InvalidArgs(_))
        ));
    }
}
