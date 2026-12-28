//! Полный прогон: cargo test --release --test mpi_vibrations
//! Требуется Open MPI с поддержкой mpirun --timeout. Сам тест MPI не инициализирует.

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

const PROBLEM: &str = "x 0 0.2 0.5 0.8 1
y 0 0.25 0.5 0.75 1
D 1
nu 0.3
pillow 0.2 0.8 0.25 0.75
ks 10
load 0.2 0.5 0.5 0.75
q 1
";

fn success(out: Output) -> String {
    let text = String::from_utf8(out.stdout).unwrap();
    assert!(
        out.status.success(),
        "{}\n{text}\n{}",
        out.status,
        String::from_utf8_lossy(&out.stderr)
    );
    text
}

#[test]
fn distributed_kernels() {
    // Cargo сам выбирает бинарники с актуальными хешами из своего target-dir.
    for ranks in 1..=5 {
        let runner = format!(
            r#"target."cfg(all())".runner = ["mpirun", "--timeout", "90", "-n", "{ranks}"]"#
        );
        let mut cargo = Command::new(env!("CARGO"));
        cargo.args(["test", "--offline", "--locked", "--config", &runner]);
        if !cfg!(debug_assertions) {
            cargo.arg("--release");
        }
        success(
            cargo
                .args([
                    "--test",
                    "mpi_bending",
                    "--test",
                    "mpi_errors",
                    "--test",
                    "mpi_operator",
                    "--",
                    "--nocapture",
                ])
                .output()
                .expect("запуск тестов MPI через Cargo"),
        );
    }
}

struct Experiment(PathBuf);

impl Experiment {
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("plate-{name}-{}", std::process::id()));
        fs::create_dir(&dir).unwrap();
        let case = Self(dir);
        fs::write(case.0.join("input.txt"), PROBLEM).unwrap();
        case
    }

    fn launch(&self, ranks: usize, file: &Path, steps: usize, tau: f64, resume: bool) -> Output {
        let mut cmd = Command::new("mpirun");
        cmd.args(["--timeout", "90", "-n", &ranks.to_string()])
            .arg(env!("CARGO_BIN_EXE_plate-vibration"))
            .args(["--threads", "1", "--input"])
            .arg(self.0.join("input.txt"))
            .arg("--checkpoint")
            .arg(file)
            .arg("--steps")
            .arg(steps.to_string())
            .arg("--tau")
            .arg(tau.to_string());
        if resume {
            cmd.arg("--resume");
        }
        cmd.output().expect("не удалось запустить mpirun")
    }

    fn solve(&self, ranks: usize, file: &Path, steps: usize, tau: f64, resume: bool) -> Report {
        let text = success(self.launch(ranks, file, steps, tau, resume));
        let mut rows = Vec::new();
        let mut segments = Vec::new();
        for line in text.lines().filter(|line| !line.trim().is_empty()) {
            let mut words = line.split_whitespace().peekable();
            let segment = words.next_if_eq(&"segment").is_some();
            let mut row = Row::new();
            while let Some(key) = words.next() {
                let value: f64 = words.next().unwrap().parse().unwrap();
                assert!(value.is_finite(), "{line}");
                assert!(row.insert(key.to_owned(), value).is_none(), "{line}");
            }
            if segment {
                segments.push(row);
            } else {
                rows.push(row);
            }
        }
        assert_eq!(rows.len(), steps + usize::from(!resume));
        assert_eq!(segments.len(), 1);
        let segment = segments.pop().unwrap();
        let last = rows.last().unwrap();
        assert_eq!(segment["energy_end"], last["energy"]);
        for key in ["work", "loss"] {
            assert_eq!(segment[key], last[key]);
        }
        for row in &rows {
            assert!((row["time"] - row["step"] * tau).abs() <= 1e-12);
            assert!((0.0..1e-6).contains(&row["residual"]), "{row:?}");
            assert!(row["loss"] >= 0.0);
            let balance = row["energy"] - segment["energy_start"] - row["work"] + row["loss"];
            assert!(balance.abs() <= 1e-9, "баланс {balance}, {row:?}");
        }
        Report { rows, segment }
    }
}

impl Drop for Experiment {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

type Row = HashMap<String, f64>;
struct Report {
    rows: Vec<Row>,
    segment: Row,
}

impl Report {
    fn check_history(&self, reference: &Self, offset: usize) {
        for (index, row) in self.rows.iter().enumerate() {
            let step = index + offset;
            assert_eq!(row["step"], step as f64);
            for key in ["time", "energy", "center_w", "work", "loss"] {
                let mut value = row[key];
                if offset > 0 && matches!(key, "work" | "loss") {
                    value += reference.rows[offset - 1][key];
                }
                let expected = reference.rows[step][key];
                assert!(
                    (value - expected).abs() <= 1e-9,
                    "шаг {step}, {key}: {value} и {expected}"
                );
            }
        }
    }
}

// Независимое чтение формата MPI-IO: заголовок и три поля по 25 узлов.
fn fields(path: &Path, steps: usize, tau: f64) -> Vec<f64> {
    let bytes = fs::read(path).unwrap();
    assert_eq!(bytes.len(), 64 + 3 * 100 * 8);
    assert_eq!(bytes[0..4], 0x314B3250_u32.to_le_bytes());
    assert_eq!(bytes[4..8], 2_u32.to_le_bytes());
    assert_eq!(bytes[8..16], 25_u64.to_le_bytes());
    assert_eq!(bytes[16..24], (steps as u64).to_le_bytes());
    assert_eq!(bytes[24..32], tau.to_le_bytes());
    assert_eq!(bytes[32..40], (steps as f64 * tau).to_le_bytes());
    bytes[64..]
        .chunks_exact(8)
        .map(|b| {
            let v = f64::from_le_bytes(b.try_into().unwrap());
            assert!(v.is_finite());
            v
        })
        .collect()
}

fn check_state(file: &Path, reference: &Path, steps: usize, tau: f64) {
    let actual = fields(file, steps, tau);
    let expected = fields(reference, steps, tau);
    for (k, name) in ["d", "v", "a"].iter().enumerate() {
        let range = k * 100..(k + 1) * 100;
        let x = &actual[range.clone()];
        let y = &expected[range];
        let norm = y.iter().copied().fold(0.0, f64::hypot);
        let error = x.iter().zip(y).map(|(a, b)| a - b).fold(0.0, f64::hypot);
        assert!(
            norm > 0.0 && error <= 1e-10 + 1e-6 * norm,
            "{name}: ошибка {error}, норма {norm}"
        );
    }
}

#[test]
fn vibrations_and_restart() {
    let case = Experiment::new("vibrations");
    let full = case.0.join("serial.bin");
    let other = case.0.join("parallel.bin");
    let prefix = case.0.join("prefix.bin");
    for (tau, count) in [(0.01, 200), (0.005, 400)] {
        let reference = case.solve(1, &full, count, tau, false);
        for ranks in [2, 3] {
            case.solve(ranks, &other, count, tau, false)
                .check_history(&reference, 0);
            check_state(&other, &full, count, tau);
        }
        let first = case.solve(2, &other, 73, tau, false);
        first.check_history(&reference, 0);
        case.solve(1, &prefix, 73, tau, false);
        check_state(&other, &prefix, 73, tau);
        let second = case.solve(3, &other, count - 73, tau, true);
        second.check_history(&reference, 74);
        check_state(&other, &full, count, tau);
        assert!((first.segment["energy_end"] - second.segment["energy_start"]).abs() <= 1e-12);
        for key in ["work", "loss"] {
            let sum = first.segment[key] + second.segment[key];
            assert!((sum - reference.segment[key]).abs() <= 1e-9, "{key}");
        }
    }
}

#[test]
fn conflicting_paths_preserve_input_and_checkpoint() {
    let case = Experiment::new("conflicting-paths");
    let input = case.0.join("input.txt");
    let checkpoint = case.0.join("state.bin");
    let alias = case.0.join("report.txt");
    fs::write(&checkpoint, b"saved checkpoint").unwrap();
    fs::hard_link(&checkpoint, &alias).unwrap();
    for (output, state) in [
        (&input, &checkpoint),
        (&alias, &checkpoint),
        (&alias, &input),
    ] {
        let result = Command::new("mpirun")
            .args(["--timeout", "15", "-n", "2"])
            .arg(env!("CARGO_BIN_EXE_plate-vibration"))
            .arg("--input")
            .arg(&input)
            .arg("--output")
            .arg(output)
            .arg("--checkpoint")
            .arg(state)
            .args(["--steps", "1", "--threads", "1"])
            .output()
            .unwrap();
        assert!(!result.status.success());
        assert!(String::from_utf8_lossy(&result.stderr).contains("invalid arguments"));
        assert_eq!(fs::read_to_string(&input).unwrap(), PROBLEM);
        assert_eq!(fs::read(&checkpoint).unwrap(), b"saved checkpoint");
    }
}

#[test]
fn invalid_checkpoint() {
    let case = Experiment::new("invalid-checkpoint");
    let path = case.0.join("state.bin");
    case.solve(2, &path, 2, 0.01, false);
    let valid = fs::read(&path).unwrap();
    // Версия 1 хранит суммы этой небольшой сетки точно в f64.
    let mut legacy = valid.clone();
    legacy[4..8].copy_from_slice(&1_u32.to_le_bytes());
    for offset in [40, 48] {
        let sum = u64::from_le_bytes(valid[offset..offset + 8].try_into().unwrap());
        assert!(sum < 1 << 53);
        legacy[offset..offset + 8].copy_from_slice(&(sum as f64).to_le_bytes());
    }
    fs::write(&path, legacy).unwrap();
    success(case.launch(3, &path, 1, 0.01, true));

    let changed = |offset: usize, value: &[u8]| {
        let mut bytes = valid.clone();
        bytes[offset..offset + value.len()].copy_from_slice(value);
        bytes
    };
    let reject = |bytes: &[u8], tau, reason: &str| {
        fs::write(&path, bytes).unwrap();
        let out = case.launch(3, &path, 1, tau, true);
        assert!(
            !out.status.success(),
            "принята повреждённая точка: {reason}"
        );
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            stderr.contains(reason),
            "ожидалось {reason}, получено {stderr}"
        );
    };
    let header = "заголовок контрольной точки";
    let nan = f64::NAN.to_le_bytes();
    // Проверяем младший бит каждой целочисленной суммы.
    reject(&changed(40, &[valid[40] ^ 1]), 0.01, header);
    reject(
        &changed(48, &[valid[48] ^ 1]),
        0.01,
        "контрольная сумма полей",
    );
    reject(&valid[..32], 0.01, "короче заголовка");
    reject(
        &changed(4, &999_u32.to_le_bytes()),
        0.01,
        "неизвестная версия",
    );
    reject(&valid[..valid.len() - 1], 0.01, header);
    reject(&changed(32, &nan), 0.01, header);
    // В исходной точке завершены два шага по 0.01. Меняем поля по одному.
    reject(&changed(32, &0.03_f64.to_le_bytes()), 0.01, header);
    reject(&changed(16, &1_u64.to_le_bytes()), 0.01, header);
    reject(
        &changed(64, &1.0_f64.to_le_bytes()),
        0.01,
        "контрольная сумма полей",
    );
    reject(&changed(64, &nan), 0.01, "неконечное число");
    reject(&valid, 0.005, "шаг контрольной точки");
    for text in [
        PROBLEM.replace("D 1", "D 2"),
        PROBLEM.replace("x 0 ", "x 0 0.1 "),
    ] {
        fs::write(case.0.join("input.txt"), text).unwrap();
        reject(&valid, 0.01, header);
    }
}
