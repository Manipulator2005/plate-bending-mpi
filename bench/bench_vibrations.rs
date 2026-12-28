//! Отдельная программа замеров. Собирается rustc, зависимостей вне std нет.
use std::{env, fs, io::Write, process::Command, time::Instant};

fn setting<T: std::str::FromStr>(name: &str, default: &str) -> T {
    env::var(name)
        .unwrap_or_else(|_| default.into())
        .parse()
        .unwrap_or_else(|_| panic!("Неверное значение {name}"))
}

fn launch(ranks: usize, threads: usize, tau: f64, name: &str, extra: &[&str]) -> f64 {
    let mut cmd = match env::var("LAUNCHER").as_deref().unwrap_or("mpirun") {
        "mpirun" => {
            let mut c = Command::new("mpirun");
            c.args(["-n", &ranks.to_string()]);
            if cfg!(target_os = "linux") {
                c.args([
                    "--map-by",
                    &format!("slot:PE={threads}"),
                    "--bind-to",
                    "core",
                    "--report-bindings",
                ]);
            }
            c
        }
        "srun" => {
            let mut c = Command::new("srun");
            let mpi =
                env::var("SLURM_MPI_TYPE").expect("Укажите SLURM_MPI_TYPE из srun --mpi=list");
            c.args([
                "--exact",
                &format!("--mpi={mpi}"),
                "-n",
                &ranks.to_string(),
                "-c",
                &threads.to_string(),
                "--cpu-bind=verbose,cores",
            ]);
            c
        }
        _ => panic!("LAUNCHER должен быть mpirun или srun"),
    };
    cmd.arg(env::args_os().nth(2).unwrap())
        .args([
            "--input",
            "input.txt",
            "--threads",
            &threads.to_string(),
            "--time",
            "2",
            "--tau",
            &tau.to_string(),
            "--output",
            &format!("{name}.txt"),
            "--checkpoint",
            &format!("{name}.bin"),
        ])
        .args(extra);
    println!("{cmd:?}");
    let start = Instant::now();
    let status = cmd.status().expect("Ошибка запуска MPI");
    let seconds = start.elapsed().as_secs_f64();
    assert!(status.success(), "{name}: {status}");
    seconds
}

// Сравниваем заголовок без суммы полей и каждое поле по норме из mpi_vibrations.
fn check(reference: &[u8], name: &str, steps: u64) {
    let data = fs::read(format!("{name}.bin")).unwrap();
    assert_eq!(data.len(), reference.len());
    assert_eq!(data[..48], reference[..48]);
    assert_eq!(data[16..24], steps.to_le_bytes());
    let len = (data.len() - 64) / 3;
    assert_eq!(
        len,
        32 * u64::from_le_bytes(data[8..16].try_into().unwrap()) as usize
    );
    for (i, field) in ["d", "v", "a"].iter().enumerate() {
        let range = 64 + i * len..64 + (i + 1) * len;
        let mut norm = 0.0_f64;
        let mut error = 0.0_f64;
        for (x, y) in data[range.clone()]
            .chunks_exact(8)
            .zip(reference[range].chunks_exact(8))
        {
            let a = f64::from_le_bytes(x.try_into().unwrap());
            let b = f64::from_le_bytes(y.try_into().unwrap());
            assert!(a.is_finite() && b.is_finite());
            norm = norm.hypot(b);
            error = error.hypot(a - b);
        }
        assert!(
            error <= 1e-10 + 1e-6 * norm,
            "{name} {field}: ошибка {error}"
        );
    }
}

fn main() {
    let mode = env::args().nth(1).unwrap();
    env::set_current_dir(env::args_os().nth(3).unwrap()).unwrap();
    let ranks = setting("SLURM_NTASKS", "1");
    let threads = setting("SLURM_CPUS_PER_TASK", "1");
    let tau: f64 = setting("TAU", "0.01");
    let steps = (2.0 / tau).round() as u64;
    assert!(steps > 0 && (steps as f64 * tau - 2.0).abs() <= 1e-8 * tau);
    let mut params = fs::OpenOptions::new()
        .append(true)
        .open("params.txt")
        .unwrap();
    writeln!(params, "tau={tau} steps={steps} time=2").unwrap();
    if mode == "restart" {
        assert!(steps > 73);
        launch(1, threads, tau, "reference", &[]);
        launch(2, threads, tau, "first", &["--steps", "73"]);
        fs::copy("first.bin", "resumed.bin").unwrap();
        launch(3, threads, tau, "resumed", &["--resume"]);
        check(&fs::read("reference.bin").unwrap(), "resumed", steps);
        return;
    }
    let (cases, repeats): (&[(usize, usize)], usize) = match mode.as_str() {
        "smoke" => (&[(1, 1), (2, 2)], 1),
        "full" => (
            &[
                (1, 1),
                (1, 2),
                (1, 4),
                (2, 1),
                (2, 2),
                (2, 4),
                (4, 1),
                (4, 2),
                (4, 4),
                (4, 8),
            ],
            setting("REPEATS", "3"),
        ),
        // База, потоки и MPI на четырёх ядрах, весь первый сокет и оба сокета.
        "short" => (
            &[(1, 1), (1, 4), (4, 1), (4, 4), (4, 8)],
            setting("REPEATS", "3"),
        ),
        "run" => (&[(ranks, threads)], 1),
        _ => panic!("Неизвестный режим {mode}"),
    };
    writeln!(params, "cases={cases:?} repeats={repeats}").unwrap();
    let mut raw = fs::File::create("timings.csv").unwrap();
    let mut summary = fs::File::create("summary.csv").unwrap();
    writeln!(raw, "ranks,threads,repeat,seconds").unwrap();
    writeln!(summary, "ranks,threads,median_seconds,speedup").unwrap();
    let mut reference = None;
    let mut baseline = None;
    for &(n, t) in cases {
        launch(n, t, tau, "warmup", &["--steps", "2"]);
        let name = format!("p{n}_t{t}");
        let mut times = Vec::new();
        for rep in 1..=repeats {
            let seconds = launch(n, t, tau, &name, &[]);
            let expected =
                reference.get_or_insert_with(|| fs::read(format!("{name}.bin")).unwrap());
            check(expected, &name, steps);
            writeln!(raw, "{n},{t},{rep},{seconds}").unwrap();
            times.push(seconds);
        }
        times.sort_by(f64::total_cmp);
        let median = (times[repeats / 2] + times[(repeats - 1) / 2]) / 2.0;
        let speedup = *baseline.get_or_insert(median) / median;
        writeln!(summary, "{n},{t},{median},{speedup}").unwrap();
    }
}
