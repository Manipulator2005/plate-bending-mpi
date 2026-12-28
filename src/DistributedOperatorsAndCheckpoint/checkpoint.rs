//! Контрольная точка: заголовок и три поля по глобальным номерам.
//!
//! Файл — последовательность байтов. Смещение компоненты берётся из
//! [`component_offset`](crate::mpi::component_offset). Числа `f64`
//! записываются в порядке little-endian. Свой кусок строки узлов пишется
//! одним коллективным вызовом: эти узлы идут в файле подряд.
//! В версии 2 суммы хешей записаны как u64 little-endian по модулю 2^64.
//! В версии 1 те же суммы хранились как f64.
//! Процесс без узлов участвует пустым срезом.

use std::ops::Range;

use mpi::collective::SystemOperation;
use mpi::traits::{CommunicatorCollectives, Equivalence};

use crate::data::Data;
use crate::errors::{ProjectError, ProjectResult};
use crate::grid::Grid;
use crate::mpi::{Context, FileSession, component_offset};

use super::agree_result;
use super::distributed::split_grid;
use super::distributed_operator::owned_node_columns;

/// Длина заголовка в байтах. Поля начинаются сразу после неё.
pub const HEADER_LEN: u64 = 64;
const MAGIC: u32 = 0x314B_3250;
const VERSION: u32 = 2;

/// Заголовок контрольной точки. Ранг процесса в него не входит.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CheckpointHeader {
    pub n_nodes: u64,
    pub completed_steps: u64,
    pub tau: f64,
    pub time: f64,
    pub parameter_checksum: u64,
    pub field_checksum: u64,
}

/// Три поля своего ранга в порядке локального куска полосы.
#[derive(Clone, Debug, PartialEq)]
pub struct CheckpointState {
    pub header: CheckpointHeader,
    pub deflection: Vec<f64>,
    pub velocity: Vec<f64>,
    pub acceleration: Vec<f64>,
}

/// write_checkpoint(ctx, file, data, completed_steps, tau, time, deflection, velocity, acceleration) -> Result<(), ProjectError>
///
/// Записать заголовок и три поля. Все ранги вызывают функцию в одном порядке.
///
/// # Arguments
/// - `ctx`: среда MPI.
/// - `file`: коллективный файл, открытый на запись.
/// - `data`: постановка. Её сумма пишется в заголовок.
/// - `completed_steps`: число уже сделанных шагов.
/// - `tau`: шаг по времени. Конечный и положительный, один на всех рангах.
/// - `time`: конечное неотрицательное время, равное `completed_steps * tau` с допуском `1e-8 * tau`.
/// - `deflection`, `velocity`, `acceleration`: куски полосы этого ранга.
///
/// # Description
/// Сначала все ранги сверяют длины, конечность чисел и одинаковость
/// `tau`, времени и числа шагов. Затем ранг 0 пишет заголовок, а каждый
/// ранг дописывает свои узлы. В строке узлы ранга идут в файле подряд,
/// поэтому на строку поля приходится один вызов.
///
/// # Returns
/// - `()`: файл содержит заголовок и три поля. Ошибка возвращается,
///   если длины не совпали или число на рангах разное.
///
/// # Example
/// ```
/// use plate_bending::DistributedOperatorsAndCheckpoint::{
///     read_checkpoint, write_checkpoint,
/// };
/// use plate_bending::data::Data;
/// use plate_bending::mpi::{FileMode, with_file};
/// use plate_bending::mpi::Context;
///
/// let ctx = Context::initialize().unwrap();
/// let data = Data::stage_one().unwrap();
/// let n = data.grid().n_dofs();
/// let (d, v, a) = (vec![0.0; n], vec![0.0; n], vec![0.0; n]);
/// let path = std::env::temp_dir().join(format!("plate-checkpoint-doc-{}", std::process::id()));
/// with_file(&ctx, &path, FileMode::Write, |file| {
///     write_checkpoint(&ctx, file, &data, 0, 0.01, 0.0, &d, &v, &a).unwrap();
/// });
/// let state = with_file(&ctx, &path, FileMode::Read, |file| {
///     read_checkpoint(&ctx, file, &data).unwrap()
/// });
/// std::fs::remove_file(&path).unwrap();
/// assert_eq!(state.header.completed_steps, 0);
/// assert_eq!(state.deflection, d);
/// ```
#[allow(clippy::too_many_arguments)]
pub fn write_checkpoint(
    ctx: &Context,
    file: &mut FileSession<'_>,
    data: &Data,
    completed_steps: u64,
    tau: f64,
    time: f64,
    deflection: &[f64],
    velocity: &[f64],
    acceleration: &[f64],
) -> ProjectResult<()> {
    let grid = data.grid();
    let fields = [deflection, velocity, acceleration];
    // Сначала узлы, потом поля, потом шаг. Сумма используется, только когда все три приняты.
    let local_sum = owned_dofs(grid, ctx.rank() as usize, ctx.size() as usize)
        .and_then(|dofs| local_field_checksum(grid.n_dofs(), &dofs, fields));
    let ready = match &local_sum {
        Err(error) => Err(invalid(error)),
        Ok(_) if step_ok(completed_steps, tau, time) => Ok(()),
        Ok(_) => Err(ProjectError::InvalidArgs(
            "шаг должен быть положительным, а время соответствовать числу выполненных шагов".into(),
        )),
    };
    agree_result(ctx, ready)?;
    let field_checksum = sum_checksum(ctx, local_sum.expect("поля приняты всеми рангами"));
    let parameter_checksum = parameter_checksum(data);
    same_scalar(ctx, parameter_checksum, "постановка")?;
    same_scalar(ctx, tau, "шаг")?;
    same_scalar(ctx, time, "время")?;
    same_scalar(ctx, completed_steps as f64, "число шагов")?;

    let header = CheckpointHeader {
        n_nodes: grid.n_nodes() as u64,
        completed_steps,
        tau,
        time,
        parameter_checksum,
        field_checksum,
    };
    // Ранг 0 пишет заголовок, остальные входят в тот же вызов пустым срезом.
    let bytes = encode_header(&header);
    if ctx.rank() == 0 {
        file.write_at_all(0, &bytes);
    } else {
        file.write_at_all(0, &[]);
    }
    write_rows(ctx, file, grid, fields);
    file.set_size(checkpoint_len(header.n_nodes));
    Ok(())
}

/// read_checkpoint(ctx, file, data) -> Result<CheckpointState, ProjectError>
///
/// Прочитать контрольную точку в свои неизвестные и сверить обе суммы.
///
/// # Arguments
/// - `ctx`: среда MPI. Число рангов может отличаться от записавшего.
/// - `file`: коллективный файл, открытый на чтение.
/// - `data`: постановка, с которой сверяется заголовок.
///
/// # Description
/// Короткий файл отвергается до чтения: неполное чтение остановило бы MPI.
/// Число узлов сверяется раньше длины файла. Свои узлы читаются по строкам.
/// После чтения сумма полей сравнивается с заголовком.
///
/// # Returns
/// - `CheckpointState`: заголовок и три куска этого ранга.
///
/// # Example
/// ```
/// use plate_bending::DistributedOperatorsAndCheckpoint::HEADER_LEN;
///
/// assert_eq!(HEADER_LEN, 64);
/// ```
pub fn read_checkpoint(
    ctx: &Context,
    file: &mut FileSession<'_>,
    data: &Data,
) -> ProjectResult<CheckpointState> {
    let grid = data.grid();
    let size = file.size();
    if size < HEADER_LEN {
        return Err(ProjectError::InvalidArgs(
            "файл контрольной точки короче заголовка".into(),
        ));
    }

    let mut bytes = [0u8; HEADER_LEN as usize];
    file.read_at_all(0, &mut bytes);
    let header = accepted_header(&bytes, size, grid, data);
    let owned = owned_dofs(grid, ctx.rank() as usize, ctx.size() as usize);
    agree_result(ctx, first_failure(&header, &owned))?;
    let header = header.expect("заголовок принят всеми рангами");
    let owned = owned.expect("узлы приняты всеми рангами");

    let [deflection, velocity, acceleration] = read_rows(ctx, file, grid, owned.len());
    let local = local_field_checksum(
        grid.n_dofs(),
        &owned,
        [&deflection, &velocity, &acceleration],
    );
    let global = sum_checksum(ctx, agree_result(ctx, local)?);
    if global != header.field_checksum {
        return Err(ProjectError::InvalidArgs(
            "контрольная сумма полей не совпала".into(),
        ));
    }
    Ok(CheckpointState {
        header,
        deflection,
        velocity,
        acceleration,
    })
}

fn step_ok(completed_steps: u64, tau: f64, time: f64) -> bool {
    // Тот же допуск в долях шага, что и в step_count решателя.
    tau.is_finite()
        && tau > 0.0
        && time.is_finite()
        && time >= 0.0
        && (completed_steps as f64 * tau - time).abs() <= 1e-8 * tau
}

/// Текст чужой ошибки становится сообщением `InvalidArgs`, как у остальных отказов записи.
fn invalid(error: &ProjectError) -> ProjectError {
    match error {
        ProjectError::InvalidArgs(text) => ProjectError::InvalidArgs(text.clone()),
        other => ProjectError::InvalidArgs(other.to_string()),
    }
}

/// Ошибка заголовка важнее ошибки узлов. Обе оборачиваются один раз.
fn first_failure<T, U>(left: &ProjectResult<T>, right: &ProjectResult<U>) -> ProjectResult<()> {
    match (left, right) {
        (Ok(_), Ok(_)) => Ok(()),
        (Err(error), _) | (_, Err(error)) => Err(invalid(error)),
    }
}

/// MPI_SUM над u64 сохраняет целочисленную сумму при смене разбиения.
fn sum_checksum(ctx: &Context, local: u64) -> u64 {
    ctx.assert_thread();
    let mut total = 0u64;
    ctx.world
        .all_reduce_into(&local, &mut total, SystemOperation::sum());
    total
}

/// Одно и то же число на всех рангах: наименьшее равно наибольшему.
fn same_scalar<T: Equivalence + Copy + PartialEq>(
    ctx: &Context,
    value: T,
    name: &str,
) -> ProjectResult<()> {
    let (mut lowest, mut highest) = (value, value);
    ctx.world
        .all_reduce_into(&value, &mut lowest, SystemOperation::min());
    ctx.world
        .all_reduce_into(&value, &mut highest, SystemOperation::max());
    agree_result(
        ctx,
        if lowest == highest {
            Ok(())
        } else {
            Err(ProjectError::InvalidArgs(format!(
                "{name} контрольной точки различается между процессами"
            )))
        },
    )
}

/// Контрольная сумма постановки. Один и тот же вход даёт одно число на всех рангах.
pub(crate) fn parameter_checksum(data: &Data) -> u64 {
    let mut total = 0u64;
    let mut index = 0u64;
    let mut push = |bytes: &[u8]| {
        total = total.wrapping_add(u64::from(mix(index, bytes)));
        index += 1;
    };
    let grid = data.grid();
    for value in grid.x_lines().iter().chain(grid.y_lines()) {
        push(&value.to_le_bytes());
    }
    for value in [
        data.flexural(),
        data.nu(),
        data.density(),
        data.pillow().x0(),
        data.pillow().x1(),
        data.pillow().y0(),
        data.pillow().y1(),
        data.ks(),
        data.load().x0(),
        data.load().x1(),
        data.load().y0(),
        data.load().y1(),
        data.q(),
    ] {
        push(&value.to_le_bytes());
    }
    for (i, j) in grid.nodes() {
        let value = data.eta(grid.x_lines()[i], grid.y_lines()[j]);
        push(&value.to_le_bytes());
    }
    total
}

/// Сумма хешей своих компонент трёх полей. Полная сумма собирается по процессам.
fn local_field_checksum(n_dofs: usize, owned: &[usize], fields: [&[f64]; 3]) -> ProjectResult<u64> {
    if fields.iter().any(|field| field.len() != owned.len()) {
        return Err(ProjectError::DimensionMismatch(
            "поля контрольной точки не совпадают с числом своих неизвестных".into(),
        ));
    }
    let mut total = 0u64;
    for (field, values) in fields.iter().enumerate() {
        for (&global, value) in owned.iter().zip(*values) {
            if global >= n_dofs || !value.is_finite() {
                return Err(ProjectError::Numerical(
                    "в контрольной точке встретилось неконечное число или чужой номер".into(),
                ));
            }
            // Старшие биты — номер поля, чтобы одна и та же компонента d, v и a не совпала.
            let index = (field as u64) << 32 | global as u64;
            total = total.wrapping_add(u64::from(mix(index, &value.to_le_bytes())));
        }
    }
    Ok(total)
}

fn mix(index: u64, bytes: &[u8]) -> u32 {
    let mut hash = 2_166_136_261u32;
    for byte in index.to_le_bytes().into_iter().chain(bytes.iter().copied()) {
        hash ^= u32::from(byte);
        hash = hash.wrapping_mul(16_777_619);
    }
    hash
}

/// Глобальные номера куска полосы в том же порядке, что локальные `u`/`v`.
fn owned_dofs(grid: &Grid, rank: usize, size: usize) -> ProjectResult<Vec<usize>> {
    let (start, width) = split_grid(rank, size, grid);
    let columns = owned_node_columns(start, width);
    let mut dofs = Vec::with_capacity(columns.len() * grid.column_dofs());
    for j in 0..grid.y_lines().len() {
        for i in columns.clone() {
            dofs.extend_from_slice(&grid.node_dofs(i, j)?);
        }
    }
    Ok(dofs)
}

fn checkpoint_len(n_nodes: u64) -> u64 {
    HEADER_LEN + 8 * 4 * n_nodes * 3
}

/// Заголовок подходит к этому файлу и этой постановке.
/// Число узлов сравнивается до длины: чужое `n_nodes` не должно переполнить её.
fn accepted_header(
    bytes: &[u8; HEADER_LEN as usize],
    size: u64,
    grid: &Grid,
    data: &Data,
) -> ProjectResult<CheckpointHeader> {
    let header = decode_header(bytes)?;
    let same = header.n_nodes == grid.n_nodes() as u64
        && size == checkpoint_len(header.n_nodes)
        && header.parameter_checksum == parameter_checksum(data)
        && step_ok(header.completed_steps, header.tau, header.time);
    if same {
        Ok(header)
    } else {
        Err(ProjectError::InvalidArgs(
            "заголовок контрольной точки не совпал с постановкой".into(),
        ))
    }
}

/// Смещения: 0 magic, 4 version, 8 узлы, 16 шаги, 24 tau, 32 время, 40 постановка, 48 поля.
fn encode_header(header: &CheckpointHeader) -> [u8; HEADER_LEN as usize] {
    let mut bytes = [0u8; HEADER_LEN as usize];
    let mut put = |at: usize, value: &[u8]| bytes[at..at + value.len()].copy_from_slice(value);
    put(0, &MAGIC.to_le_bytes());
    put(4, &VERSION.to_le_bytes());
    put(8, &header.n_nodes.to_le_bytes());
    put(16, &header.completed_steps.to_le_bytes());
    put(24, &header.tau.to_le_bytes());
    put(32, &header.time.to_le_bytes());
    put(40, &header.parameter_checksum.to_le_bytes());
    put(48, &header.field_checksum.to_le_bytes());
    bytes
}

fn decode_header(bytes: &[u8; HEADER_LEN as usize]) -> ProjectResult<CheckpointHeader> {
    let word = |at: usize| u32::from_le_bytes(bytes[at..at + 4].try_into().expect("4 байта"));
    let wide = |at: usize| u64::from_le_bytes(bytes[at..at + 8].try_into().expect("8 байт"));
    let real = |at: usize| f64::from_le_bytes(bytes[at..at + 8].try_into().expect("8 байт"));
    let version = word(4);
    if word(0) != MAGIC || !matches!(version, 1 | VERSION) {
        return Err(ProjectError::InvalidArgs(
            "неизвестная версия контрольной точки".into(),
        ));
    }
    let checksum = |at| {
        if version == VERSION {
            return Ok(wide(at));
        }
        // Старая сумма неотрицательна и целая. Выше 2^53 она могла округлиться.
        let value = real(at);
        if !(0.0..=(1u64 << 53) as f64).contains(&value) || value.fract() != 0.0 {
            return Err(ProjectError::InvalidArgs(
                "некорректная или неточная контрольная сумма версии 1".into(),
            ));
        }
        Ok(value as u64)
    };
    Ok(CheckpointHeader {
        n_nodes: wide(8),
        completed_steps: wide(16),
        tau: real(24),
        time: real(32),
        parameter_checksum: checksum(40)?,
        field_checksum: checksum(48)?,
    })
}

fn owned_columns(ctx: &Context, grid: &Grid) -> Range<usize> {
    let (start, width) = split_grid(ctx.rank() as usize, ctx.size() as usize, grid);
    owned_node_columns(start, width)
}

/// Смещение строки `j` поля `field` и слоты этой строки в локальном векторе.
fn row_span(grid: &Grid, columns: &Range<usize>, field: u64, j: usize) -> (u64, Range<usize>) {
    let width = 4 * columns.len();
    let node = (columns.start + grid.x_lines().len() * j) as u64;
    let offset = component_offset(HEADER_LEN, grid.n_nodes() as u64, field, node, 0);
    (offset, width * j..width * (j + 1))
}

fn write_rows(ctx: &Context, file: &mut FileSession<'_>, grid: &Grid, fields: [&[f64]; 3]) {
    let columns = owned_columns(ctx, grid);
    for (field, values) in fields.iter().enumerate() {
        for j in 0..grid.y_lines().len() {
            let (offset, slots) = row_span(grid, &columns, field as u64, j);
            file.write_f64_at_all(offset, &values[slots]);
        }
    }
}

fn read_rows(
    ctx: &Context,
    file: &mut FileSession<'_>,
    grid: &Grid,
    owned_len: usize,
) -> [Vec<f64>; 3] {
    let columns = owned_columns(ctx, grid);
    let mut fields = std::array::from_fn(|_| vec![0.0; owned_len]);
    for (field, values) in fields.iter_mut().enumerate() {
        for j in 0..grid.y_lines().len() {
            let (offset, slots) = row_span(grid, &columns, field as u64, j);
            file.read_f64_at_all(offset, &mut values[slots]);
        }
    }
    fields
}

#[cfg(test)]
mod tests {
    use super::{
        CheckpointHeader, checkpoint_len, decode_header, encode_header, local_field_checksum,
        owned_dofs, parameter_checksum, read_checkpoint, step_ok, write_checkpoint,
    };
    use crate::data::Data;
    use crate::mpi::{Context, FileMode, with_file};

    #[test]
    fn checkpoint_time_matches_completed_steps_with_roundoff() {
        assert!(step_ok(0, 0.01, 0.0));
        assert!(step_ok(3, 0.1, 0.3));
        assert!(step_ok(73, 0.01, 0.73));
        assert!(!step_ok(73, 0.01, 1.25));
        assert!(!step_ok(74, 0.01, 0.73));
        assert!(!step_ok(2, f64::MAX, f64::MAX));
    }

    #[test]
    fn parameter_checksum_is_stable() {
        let data = Data::stage_one().unwrap();
        assert_eq!(parameter_checksum(&data), parameter_checksum(&data));
    }

    #[test]
    fn header_round_trip_keeps_fields() {
        let header = CheckpointHeader {
            n_nodes: 9,
            completed_steps: 3,
            tau: 0.01,
            time: 0.03,
            parameter_checksum: (1u64 << 53) + 1,
            field_checksum: u64::MAX,
        };
        let bytes = encode_header(&header);
        assert_eq!(bytes.len() as u64, 64);
        assert_eq!(checkpoint_len(9), 64 + 8 * 4 * 9 * 3);
        assert_eq!(&bytes[40..48], &header.parameter_checksum.to_le_bytes());
        assert_eq!(&bytes[48..56], &header.field_checksum.to_le_bytes());
        assert_eq!(decode_header(&bytes).unwrap(), header);
        assert!(decode_header(&[0u8; 64]).is_err());
    }

    #[test]
    fn owned_dofs_of_several_ranks_cover_all_once() {
        let data = Data::stage_one().unwrap();
        let grid = data.grid();
        for size in [1usize, 2, 3, 5] {
            let mut hits = vec![0usize; grid.n_dofs()];
            for rank in 0..size {
                let owned = owned_dofs(grid, rank, size).unwrap();
                let fields = [
                    vec![0.0; owned.len()],
                    vec![0.0; owned.len()],
                    vec![0.0; owned.len()],
                ];
                local_field_checksum(grid.n_dofs(), &owned, [&fields[0], &fields[1], &fields[2]])
                    .unwrap();
                for global in owned {
                    hits[global] += 1;
                }
            }
            assert!(hits.iter().all(|hit| *hit == 1), "size {size}");
        }
    }

    #[test]
    fn roundtrip_restores_fields_and_rejects_a_short_file() {
        let ctx = Context::initialize().expect("MPI");
        let large = (1u64 << 53) + 1;
        assert_eq!(
            super::sum_checksum(&ctx, large),
            large.wrapping_mul(ctx.size() as u64)
        );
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
            let inconsistent = write_checkpoint(
                &ctx,
                file,
                &data,
                4,
                0.01,
                0.05,
                &deflection,
                &velocity,
                &acceleration,
            );
            assert!(inconsistent.is_err());
            write_checkpoint(
                &ctx,
                file,
                &data,
                4,
                0.01,
                0.04,
                &deflection,
                &velocity,
                &acceleration,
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
}
