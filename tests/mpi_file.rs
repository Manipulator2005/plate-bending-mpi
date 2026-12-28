//! Запись и чтение MPI-IO одним процессом.
//!
//! `MPI_Init` допускается один раз на процесс, поэтому тест живёт в своём бинарнике.

use plate_bending::mpi::{Context, FileMode, with_file};
use std::fs;

#[test]
fn one_process_roundtrip_keeps_little_endian_values() {
    let ctx = Context::initialize().expect("MPI");
    let path = std::env::temp_dir().join(format!("plate-mpi-{}", std::process::id()));
    let values = [1.0, -2.5, 4.0];
    with_file(&ctx, &path, FileMode::Write, |file| {
        file.write_f64_at_all(8, &values);
        file.set_size(8 + 8 * values.len() as u64);
    });
    let mut loaded = [0.0; 3];
    with_file(&ctx, &path, FileMode::Read, |file| {
        assert_eq!(file.size(), 32);
        file.read_f64_at_all(8, &mut loaded);
    });
    fs::remove_file(&path).unwrap();
    assert_eq!(loaded, values);
}
