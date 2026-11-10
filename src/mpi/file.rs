//! Коллективное чтение и запись файла по явным смещениям в байтах.
//!
//! Вид файла — `MPI_BYTE`, поэтому смещение `write_at_all` измеряется в байтах.
//! Числа `f64` записываются в порядке little-endian, а не образом структуры Rust.
//! Все процессы вызывают одни и те же функции в одном порядке. Процесс без данных
//! передаёт пустой срез.

use crate::mpi::Context;
use mpi::collective::SystemOperation;
use mpi::ffi;
use mpi::traits::*;
use std::ffi::CString;
use std::os::unix::ffi::OsStrExt;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::Path;

/// Номера коллективных операций для [`Context::agree`].
const OP_OPEN: i32 = 0;
const OP_WRITE: i32 = 1;
const OP_READ: i32 = 2;
const OP_SET_SIZE: i32 = 3;
const OP_GET_SIZE: i32 = 4;
/// Проверка числа переданных байт. Прибавляется к номеру записи или чтения.
const OP_COUNT: i32 = 10;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FileMode {
    Write,
    Read,
}

struct FileOwner<'ctx> {
    ctx: &'ctx Context,
    raw: ffi::MPI_File,
    open: bool,
}

impl Drop for FileOwner<'_> {
    fn drop(&mut self) {
        if self.open {
            self.ctx.abort(91);
        }
    }
}

/// Открытый коллективный файл. Его даёт только [`with_file`].
pub struct FileSession<'ctx> {
    ctx: &'ctx Context,
    raw: ffi::MPI_File,
    mode: FileMode,
}

impl FileSession<'_> {
    /// Записать `bytes` по смещению `offset`. Пустой срез — участие с нулевой длиной.
    pub fn write_at_all(&mut self, offset: u64, bytes: &[u8]) {
        self.prepare(OP_WRITE, FileMode::Write, offset, bytes.len());
        unsafe {
            let mut status = std::mem::zeroed();
            self.ctx.check(ffi::MPI_File_write_at_all(
                self.raw,
                offset as ffi::MPI_Offset,
                bytes.as_ptr().cast(),
                bytes.len() as i32,
                ffi::RSMPI_UINT8_T,
                &mut status,
            ));
            self.finish(OP_WRITE, bytes.len(), &status);
        }
    }

    /// Прочитать в `bytes` начиная со смещения `offset`.
    pub fn read_at_all(&mut self, offset: u64, bytes: &mut [u8]) {
        self.prepare(OP_READ, FileMode::Read, offset, bytes.len());
        unsafe {
            let mut status = std::mem::zeroed();
            self.ctx.check(ffi::MPI_File_read_at_all(
                self.raw,
                offset as ffi::MPI_Offset,
                bytes.as_mut_ptr().cast(),
                bytes.len() as i32,
                ffi::RSMPI_UINT8_T,
                &mut status,
            ));
            self.finish(OP_READ, bytes.len(), &status);
        }
    }

    /// Записать `values` в little-endian по смещению `offset`.
    pub fn write_f64_at_all(&mut self, offset: u64, values: &[f64]) {
        let bytes: Vec<u8> = values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        self.write_at_all(offset, &bytes);
    }

    /// Прочитать little-endian `f64` в `values`.
    pub fn read_f64_at_all(&mut self, offset: u64, values: &mut [f64]) {
        let mut bytes = vec![0u8; values.len() * 8];
        self.read_at_all(offset, &mut bytes);
        for (slot, chunk) in values.iter_mut().zip(bytes.chunks_exact(8)) {
            let bytes: [u8; 8] = chunk.try_into().expect("chunk of 8 bytes");
            *slot = f64::from_le_bytes(bytes);
        }
    }

    fn prepare(&self, operation: i32, mode: FileMode, offset: u64, len: usize) {
        self.ctx.assert_thread();
        self.ctx.agree(
            operation,
            self.mode == mode && fit_offset(offset).is_some() && len <= i32::MAX as usize,
        );
    }

    fn finish(&self, operation: i32, len: usize, status: &ffi::MPI_Status) {
        let mut actual = 0;
        unsafe {
            self.ctx
                .check(ffi::MPI_Get_count(status, ffi::RSMPI_UINT8_T, &mut actual));
        }
        self.ctx.agree(operation + OP_COUNT, actual == len as i32);
    }

    /// Задать общий размер файла. Все процессы передают одно и то же число.
    pub fn set_size(&mut self, size: u64) {
        self.ctx.assert_thread();
        let size = fit_offset(size);
        let mut lo = 0u64;
        let mut hi = 0u64;
        self.ctx
            .world
            .all_reduce_into(&size.unwrap_or(u64::MAX), &mut lo, SystemOperation::min());
        self.ctx
            .world
            .all_reduce_into(&size.unwrap_or(0), &mut hi, SystemOperation::max());
        self.ctx.agree(
            OP_SET_SIZE,
            self.mode == FileMode::Write && size.is_some() && lo == hi,
        );
        unsafe {
            self.ctx.check(ffi::MPI_File_set_size(
                self.raw,
                size.unwrap() as ffi::MPI_Offset,
            ));
        }
    }

    /// Размер файла в байтах. Все процессы получают одно значение.
    pub fn size(&self) -> u64 {
        self.ctx.assert_thread();
        let mut size = 0;
        unsafe {
            self.ctx.check(ffi::MPI_File_get_size(self.raw, &mut size));
        }
        let size = size as u64;
        let mut lo = 0u64;
        let mut hi = 0u64;
        self.ctx
            .world
            .all_reduce_into(&size, &mut lo, SystemOperation::min());
        self.ctx
            .world
            .all_reduce_into(&size, &mut hi, SystemOperation::max());
        self.ctx.agree(OP_GET_SIZE, lo == hi);
        size
    }
}

fn fit_offset(offset: u64) -> Option<u64> {
    ffi::MPI_Offset::try_from(offset)
        .ok()
        .map(|value| value as u64)
}
