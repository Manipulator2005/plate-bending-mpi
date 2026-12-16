//! Отчёт этапа 2: строки шага, итог отрезка и прогиб в центральном узле.
//!
//! Ранг 0 пишет текст в файл результата или в стандартный вывод. Энергию,
//! работу и потери считает вызывающий: здесь они только попадают в строку.

use std::fs::{File, OpenOptions};
use std::io::{self, Write};
use std::path::Path;

use crate::DistributedOperatorsAndCheckpoint::owned_local_dof;
use crate::errors::{ProjectError, ProjectResult};
use crate::grid::Grid;
use crate::mpi::Context;

/// Итог одного запуска: пройденные шаги и величины последнего отрезка.
pub struct Segment {
    /// Число уже сделанных шагов, включая шаги из контрольной точки.
    pub completed_steps: u64,
    /// Механическая энергия в начале этого отрезка.
    pub energy_start: f64,
    /// Механическая энергия после последнего шага этого отрезка.
    pub energy_end: f64,
    /// Работа нагрузки на этом отрезке.
    pub work: f64,
    /// Потери вязкости на этом отрезке.
    pub loss: f64,
    /// Прогиб `w` в узле, ближайшем к центру пластины.
    pub center_w: f64,
    /// Невязка последнего линейного решения.
    pub last_residual: f64,
}

/// Открыть отчёт на ранге 0. При продолжении новый отрезок дописывается в конец.
pub(crate) fn open_output(
    ctx: &Context,
    path: Option<&Path>,
    append: bool,
) -> ProjectResult<Option<File>> {
    let opened = if ctx.rank() == 0 {
        match path {
            Some(path) => OpenOptions::new()
                .create(true)
                .write(true)
                .append(append)
                .truncate(!append)
                .open(path)
                .map(Some),
            None => Ok(None),
        }
    } else {
        Ok(None)
    };
    if ctx.allreduce_sum(if opened.is_ok() { 0.0 } else { 1.0 }) != 0.0 {
        return match opened {
            Err(error) => Err(error.into()),
            Ok(_) => Err(ProjectError::InvalidArgs(
                "один из процессов не открыл файл результата".into(),
            )),
        };
    }
    Ok(opened.expect("файл результата открыт"))
}

/// Прогиб `w` в центральном узле. Узел принадлежит одному рангу, остальные дают нуль.
pub(crate) fn center_deflection(ctx: &Context, grid: &Grid, deflection: &[f64]) -> f64 {
    let (i, j) = center_node(grid);
    let local = grid
        .node_dofs(i, j)
        .ok()
        .and_then(|dofs| owned_local_dof(grid, ctx, dofs[0]))
        .map_or(0.0, |slot| deflection[slot]);
    ctx.allreduce_sum(local)
}

fn center_node(grid: &Grid) -> (usize, usize) {
    let (target_x, target_y) = (grid.lx() / 2.0, grid.ly() / 2.0);
    let mut best = (0usize, 0usize);
    let mut best_distance = f64::MAX;
    for (i, j) in grid.nodes() {
        let dx = grid.x_lines()[i] - target_x;
        let dy = grid.y_lines()[j] - target_y;
        let distance = dx * dx + dy * dy;
        if distance < best_distance {
            best_distance = distance;
            best = (i, j);
        }
    }
    best
}

pub(crate) fn emit(ctx: &Context, output: &mut Option<File>, text: &str) -> ProjectResult<()> {
    let failed = if ctx.rank() == 0 {
        write_line(output, text).is_err()
    } else {
        false
    };
    if ctx.allreduce_sum(if failed { 1.0 } else { 0.0 }) == 0.0 {
        Ok(())
    } else {
        Err(ProjectError::Io(io::Error::other(
            "не удалось записать строку шага",
        )))
    }
}

fn write_line(output: &mut Option<File>, text: &str) -> io::Result<()> {
    match output {
        Some(file) => writeln!(file, "{text}"),
        None => writeln!(io::stdout(), "{text}"),
    }
}

/// Одна строка шага в отчёте.
pub(crate) struct StepLine {
    pub step: u64,
    pub time: f64,
    pub energy: f64,
    pub work: f64,
    pub loss: f64,
    pub center_w: f64,
    pub residual: f64,
    pub iterations: usize,
}

pub(crate) fn line(row: &StepLine) -> String {
    format!(
        "step {step} time {time} energy {energy} work {work} loss {loss} center_w {center_w} residual {residual} iterations {iterations}",
        step = row.step,
        time = row.time,
        energy = row.energy,
        work = row.work,
        loss = row.loss,
        center_w = row.center_w,
        residual = row.residual,
        iterations = row.iterations,
    )
}

pub(crate) fn segment_line(energy_start: f64, energy_end: f64, work: f64, loss: f64) -> String {
    format!("segment energy_start {energy_start} energy_end {energy_end} work {work} loss {loss}")
}

#[cfg(test)]
mod tests {
    use super::center_node;
    use crate::data::Data;

    #[test]
    fn center_node_is_the_middle_of_the_plate() {
        let grid = Data::stage_one().unwrap().grid().clone();
        let (i, j) = center_node(&grid);
        assert_eq!((grid.x_lines()[i], grid.y_lines()[j]), (0.5, 0.5));
    }
}
