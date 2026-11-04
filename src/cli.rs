//! Command-line settings of the stage-one program.
//!
//! The program reads one input file. The result goes to the `--output` file,
//! or to standard output when `--output` is absent. The number of worker
//! threads is optional and defaults to the number of available CPU cores.

use std::ffi::OsString;
use std::path::PathBuf;
use std::thread;

use clap::error::ErrorKind;
use clap::{Arg, Command, value_parser};

use crate::errors::{ProjectError, ProjectResult};

const INPUT: &str = "input";
const OUTPUT: &str = "output";
const THREADS: &str = "threads";

/// Settings of one run, as given on the command line.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Config {
    /// Input file: a text problem or a `.pmf` grid.
    pub input_path: PathBuf,
    /// Result file: a text file (a `.pmf` path is rejected by the writer).
    /// `None` means standard output.
    pub output_path: Option<PathBuf>,
    /// Number of worker threads, at least 1.
    pub threads: usize,
}

impl Config {
    /// Parses process arguments with `clap`.
    ///
    /// The iterator must start with the executable name, as [`std::env::args`] does.
    /// `--help` and `--version` print their text and end the process with success.
    ///
    /// # Errors
    ///
    /// Returns [`ProjectError::InvalidArgs`] for a missing, repeated or unknown
    /// option and for a thread count that is not a positive integer.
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

/// The `clap` description of the command line.
fn command() -> Command {
    Command::new("plate-bending")
        .about("Static plate bending (stage one)")
        .version(env!("CARGO_PKG_VERSION"))
        .arg(
            Arg::new(INPUT)
                .long(INPUT)
                .value_name("PATH")
                .required(true)
                .value_parser(value_parser!(PathBuf))
                .help("Input file: a text problem or a .pmf grid"),
        )
        .arg(
            Arg::new(OUTPUT)
                .long(OUTPUT)
                .value_name("PATH")
                .value_parser(value_parser!(PathBuf))
                .help("Result file, a text file, not .pmf [default: standard output]"),
        )
        .arg(
            Arg::new(THREADS)
                .long(THREADS)
                .value_name("N")
                .value_parser(value_parser!(u64).range(1..))
                .help("Number of worker threads [default: available cores]"),
        )
}

/// The input path; `clap` has already checked that it is present.
fn input_path(matches: &clap::ArgMatches) -> ProjectResult<PathBuf> {
    matches
        .get_one::<PathBuf>(INPUT)
        .cloned()
        .ok_or_else(|| ProjectError::InvalidArgs(format!("missing --{INPUT}")))
}

/// The requested thread count, or the number of available cores.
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
