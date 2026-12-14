//! Параметры командной строки программы первого этапа.
//!
//! Программа читает один входной файл. Результат идёт в файл `--output`
//! или в стандартный вывод, если `--output` не задан. Число рабочих
//! потоков необязательно и по умолчанию равно числу доступных ядер.

use std::ffi::OsString;
use std::path::PathBuf;
use std::thread;

use clap::error::ErrorKind;
use clap::{Arg, Command, value_parser};

use crate::errors::{ProjectError, ProjectResult};

const INPUT: &str = "input";
const OUTPUT: &str = "output";
const THREADS: &str = "threads";

/// Параметры одного запуска, как они заданы в командной строке.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Config {
    /// Входной файл: текстовая постановка или сетка `.pmf`.
    pub input_path: PathBuf,
    /// Файл результата: текстовый (путь `.pmf` запись отклоняет).
    /// `None` означает стандартный вывод.
    pub output_path: Option<PathBuf>,
    /// Число рабочих потоков, не меньше 1.
    pub threads: usize,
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
    /// или неизвестен, и если число потоков не является положительным целым.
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

        Ok(Self {
            input_path: input_path(&matches)?,
            output_path: matches.get_one::<PathBuf>(OUTPUT).cloned(),
            threads: threads(&matches)?,
        })
    }
}

/// Описание командной строки для `clap`.
fn command() -> Command {
    Command::new("plate-bending")
        .about("Статический изгиб пластины (первый этап)")
        .version(env!("CARGO_PKG_VERSION"))
        .arg(
            Arg::new(INPUT)
                .long(INPUT)
                .value_name("PATH")
                .required(true)
                .value_parser(value_parser!(PathBuf))
                .help("Входной файл: текстовая постановка или сетка .pmf"),
        )
        .arg(
            Arg::new(OUTPUT)
                .long(OUTPUT)
                .value_name("PATH")
                .value_parser(value_parser!(PathBuf))
                .help("Файл результата, текстовый, не .pmf [по умолчанию: стандартный вывод]"),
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
    fn reads_both_paths_and_threads() {
        let config = parse(&[
            "plate-bending",
            "--input",
            "in.txt",
            "--output",
            "out.txt",
            "--threads",
            "4",
        ])
        .unwrap();
        assert_eq!(config.input_path, PathBuf::from("in.txt"));
        assert_eq!(config.output_path, Some(PathBuf::from("out.txt")));
        assert_eq!(config.threads, 4);
    }

    #[test]
    fn output_defaults_to_standard_output() {
        let config = parse(&["plate-bending", "--input", "in.txt"]).unwrap();
        assert_eq!(config.input_path, PathBuf::from("in.txt"));
        assert_eq!(config.output_path, None);
    }

    #[test]
    fn threads_default_to_the_available_cores() {
        let config = parse(&["plate-bending", "--input", "in.txt", "--output", "out.txt"]).unwrap();
        assert!(config.threads >= 1);
    }

    #[test]
    fn paths_with_spaces_stay_whole() {
        let config = parse(&[
            "plate-bending",
            "--input",
            "my dir/in.txt",
            "--output",
            "my dir/out.txt",
        ])
        .unwrap();
        assert_eq!(config.input_path, PathBuf::from("my dir/in.txt"));
        assert_eq!(config.output_path, Some(PathBuf::from("my dir/out.txt")));
    }

    #[test]
    fn input_path_is_required() {
        assert!(matches!(
            parse(&["plate-bending", "--output", "out.txt"]),
            Err(ProjectError::InvalidArgs(_))
        ));
        assert!(matches!(
            parse(&["plate-bending"]),
            Err(ProjectError::InvalidArgs(_))
        ));
    }

    #[test]
    fn rejects_zero_and_non_numeric_threads() {
        for bad in ["0", "-1", "two", "1.5"] {
            let result = parse(&[
                "plate-bending",
                "--input",
                "a",
                "--output",
                "b",
                "--threads",
                bad,
            ]);
            assert!(
                matches!(result, Err(ProjectError::InvalidArgs(_))),
                "threads {bad}"
            );
        }
    }

    #[test]
    fn rejects_unknown_and_repeated_options() {
        assert!(matches!(
            parse(&[
                "plate-bending",
                "--input",
                "a",
                "--output",
                "b",
                "--verbose"
            ]),
            Err(ProjectError::InvalidArgs(_))
        ));
        assert!(matches!(
            parse(&[
                "plate-bending",
                "--input",
                "a",
                "--input",
                "c",
                "--output",
                "b"
            ]),
            Err(ProjectError::InvalidArgs(_))
        ));
    }
}
