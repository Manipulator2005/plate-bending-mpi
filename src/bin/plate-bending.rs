use std::process::ExitCode;

use plate_bending::cli::Config;

fn main() -> ExitCode {
    let result =
        Config::from_args(std::env::args_os()).and_then(|config| plate_bending::run(&config));
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("{error}");
            ExitCode::FAILURE
        }
    }
}
