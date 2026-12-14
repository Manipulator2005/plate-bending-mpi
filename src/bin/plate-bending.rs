use std::process::ExitCode;

use plate_bending::cli::bending::Config;

fn main() -> ExitCode {
    let result = Config::from_args(std::env::args_os())
        .and_then(|config| plate_bending::run(plate_bending::Stage::Bending(&config)).map(|_| ()));
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("{error}");
            ExitCode::FAILURE
        }
    }
}
