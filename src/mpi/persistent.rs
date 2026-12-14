//! Подготовленные point-to-point обмены по образцу лекции 5 (`mpi_support`).
//!
//! В крейте `mpi` 0.8.2 раздел 3.9 не реализован: `MPI_Send_init` / `Recv_init`
//! вызываются через `mpi::ffi`. Буфер лежит в `Box<[f64]>` и не меняет адрес
//! при перемещении [`PersistentSend`] или [`PersistentRecv`].
//! У каждого объекта один запрос: либо только отправка, либо только приём.

use crate::mpi::Context;
use mpi::ffi;
use mpi::raw::AsRaw;
use mpi::traits::*;

#[derive(Clone, Copy, PartialEq, Eq)]
enum State {
    Inactive,
    ActiveOrUnknown,
}

/// Набор постоянных запросов. Пока состояние не `Inactive`, буферы трогать нельзя.
struct Requests<'ctx, const N: usize> {
    context: &'ctx Context,
    handles: [ffi::MPI_Request; N],
    registered: usize,
    state: State,
}

impl<'ctx, const N: usize> Requests<'ctx, N> {
    fn new(context: &'ctx Context) -> Self {
        Self {
            context,
            handles: [unsafe { ffi::RSMPI_REQUEST_NULL }; N],
            registered: 0,
            state: State::Inactive,
        }
    }

    fn registered(&mut self, code: i32) {
        if code != ffi::MPI_SUCCESS as i32 {
            self.free_inactive();
            self.abort(code);
        }
        self.registered += 1;
    }

    fn abort(&self, code: i32) -> ! {
        self.context.abort(code)
    }

    fn assert_inactive(&self) {
        self.context.assert_thread();
        if self.state != State::Inactive {
            self.abort(1);
        }
    }

    fn complete(&mut self) {
        self.assert_inactive();
        self.state = State::ActiveOrUnknown;
        let start = if N == 1 {
            unsafe { ffi::MPI_Start(self.handles.as_mut_ptr()) }
        } else {
            unsafe { ffi::MPI_Startall(N as i32, self.handles.as_mut_ptr()) }
        };
        if start != ffi::MPI_SUCCESS as i32 {
            self.abort(start);
        }
        let wait = if N == 1 {
            unsafe { ffi::MPI_Wait(self.handles.as_mut_ptr(), ffi::RSMPI_STATUS_IGNORE) }
        } else {
            unsafe {
                ffi::MPI_Waitall(
                    N as i32,
                    self.handles.as_mut_ptr(),
                    ffi::RSMPI_STATUSES_IGNORE,
                )
            }
        };
        if wait != ffi::MPI_SUCCESS as i32 {
            self.abort(wait);
        }
        self.state = State::Inactive;
    }

    fn free_inactive(&mut self) {
        self.assert_inactive();
        while self.registered != 0 {
            let i = self.registered - 1;
            let code = unsafe { ffi::MPI_Request_free(&mut self.handles[i]) };
            if code != ffi::MPI_SUCCESS as i32 {
                self.abort(code);
            }
            self.registered -= 1;
        }
    }
}

impl<const N: usize> Drop for Requests<'_, N> {
    fn drop(&mut self) {
        self.free_inactive();
    }
}

fn check_endpoint(context: &Context, peer: i32, tag: i32) {
    context.assert_thread();
    assert!((0..context.size()).contains(&peer), "ранг соседа");
    assert!(
        (0..=32767).contains(&tag),
        "метка из переносимого диапазона"
    );
}

fn message_count(len: usize) -> i32 {
    i32::try_from(len).expect("число элементов не помещается в счётчик MPI")
}

/// Постоянная отправка одному соседу. Запрос один: приёма нет.
///
/// Запросы освобождаются раньше памяти буфера.
pub struct PersistentSend<'ctx> {
    requests: Requests<'ctx, 1>,
    buffer: Box<[f64]>,
}

impl<'ctx> PersistentSend<'ctx> {
    /// Подготовить `MPI_Send_init` процессу `destination`.
    pub fn new(context: &'ctx Context, destination: i32, tag: i32, len: usize) -> Self {
        check_endpoint(context, destination, tag);
        let count = message_count(len);
        let buffer = vec![0.0; len].into_boxed_slice();
        let mut requests = Requests::new(context);
        let code = unsafe {
            ffi::MPI_Send_init(
                buffer.as_ptr().cast(),
                count,
                f64::equivalent_datatype().as_raw(),
                destination,
                tag,
                context.world.as_raw(),
                &mut requests.handles[0],
            )
        };
        requests.registered(code);
        Self { requests, buffer }
    }

    /// Скопировать `input` в буфер и дождаться завершения отправки.
    pub fn send(&mut self, input: &[f64]) {
        self.requests.assert_inactive();
        assert_eq!(input.len(), self.buffer.len(), "длина входного буфера");
        self.buffer.copy_from_slice(input);
        self.requests.complete();
    }
}

/// Постоянный приём от одного соседа. Запрос один: отправки нет.
///
/// Запросы освобождаются раньше памяти буфера.
pub struct PersistentRecv<'ctx> {
    requests: Requests<'ctx, 1>,
    buffer: Box<[f64]>,
}

impl<'ctx> PersistentRecv<'ctx> {
    /// Подготовить `MPI_Recv_init` от процесса `source`.
    pub fn new(context: &'ctx Context, source: i32, tag: i32, len: usize) -> Self {
        check_endpoint(context, source, tag);
        let count = message_count(len);
        let mut buffer = vec![0.0; len].into_boxed_slice();
        let mut requests = Requests::new(context);
        let code = unsafe {
            ffi::MPI_Recv_init(
                buffer.as_mut_ptr().cast(),
                count,
                f64::equivalent_datatype().as_raw(),
                source,
                tag,
                context.world.as_raw(),
                &mut requests.handles[0],
            )
        };
        requests.registered(code);
        Self { requests, buffer }
    }

    /// Дождаться приёма и записать буфер в `output`.
    pub fn recv(&mut self, output: &mut [f64]) {
        self.requests.assert_inactive();
        assert_eq!(output.len(), self.buffer.len(), "длина выходного буфера");
        self.requests.complete();
        output.copy_from_slice(&self.buffer);
    }
}
