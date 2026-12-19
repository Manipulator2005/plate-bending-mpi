//! Колебания второго этапа. Аргументы разбирает `cli::vibrations::Config`, счёт делает `run`.

use std::process::ExitCode;

use plate_bending::DistributedOperatorsAndCheckpoint::agree_result;
use plate_bending::cli::vibrations::Config;
use plate_bending::mpi::Context;
use plate_bending::{Stage, run};

fn main() -> ExitCode {
    let ctx = match Context::initialize() {
        Ok(ctx) => ctx,
        Err(plate_bending::mpi::Unavailable(message)) => {
            eprintln!("{message}");
            return ExitCode::FAILURE;
        }
    };
    let result = agree_result(&ctx, Config::from_args(std::env::args_os()))
        .and_then(|config| run(Stage::Vibration(&ctx, &config)).map(|_| ()));
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            if ctx.rank() == 0 {
                eprintln!("{error}");
            }
            ExitCode::FAILURE
        }
    }
}
