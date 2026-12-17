//! Запись и чтение контрольной точки одним процессом.
//!
//! `MPI_Init` допускается один раз на процесс, поэтому тест живёт в своём бинарнике.

use plate_bending::DistributedOperatorsAndCheckpoint::{
    CheckpointRecord, read_checkpoint, write_checkpoint,
};
use plate_bending::data::Data;
use plate_bending::mpi::{Context, FileMode, with_file};

#[test]
fn roundtrip_restores_fields_and_rejects_a_short_file() {
    let ctx = Context::initialize().expect("MPI");
    if ctx.size() != 1 {
        return;
    }
    let data = Data::stage_one().unwrap();
    let n = data.grid().n_dofs();
    let deflection: Vec<f64> = (0..n).map(|k| k as f64 * 0.01).collect();
    let velocity: Vec<f64> = (0..n).map(|k| -(k as f64)).collect();
    let acceleration = vec![0.25; n];
    let path = std::env::temp_dir().join(format!(
        "plate-checkpoint-{}-{}",
        std::process::id(),
        ctx.rank()
    ));

    with_file(&ctx, &path, FileMode::Write, |file| {
        write_checkpoint(
            &ctx,
            file,
            &data,
            CheckpointRecord {
                completed_steps: 4,
                tau: 0.01,
                time: 0.04,
                deflection: &deflection,
                velocity: &velocity,
                acceleration: &acceleration,
            },
        )
        .unwrap();
    });
    let state = with_file(&ctx, &path, FileMode::Read, |file| {
        read_checkpoint(&ctx, file, &data).unwrap()
    });
    assert_eq!(state.header.completed_steps, 4);
    assert_eq!(state.header.tau, 0.01);
    assert_eq!(state.header.time, 0.04);
    assert_eq!(state.deflection, deflection);
    assert_eq!(state.velocity, velocity);
    assert_eq!(state.acceleration, acceleration);

    with_file(&ctx, &path, FileMode::Write, |file| {
        file.set_size(16);
    });
    let short = with_file(&ctx, &path, FileMode::Read, |file| {
        read_checkpoint(&ctx, file, &data)
    });
    std::fs::remove_file(&path).unwrap();
    assert!(short.is_err());
}
