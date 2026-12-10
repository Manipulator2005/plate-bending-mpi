//! Подготовленные point-to-point обмены по образцу лекции 5 (`mpi_support`).
//!
//! В крейте `mpi` 0.8.2 раздел 3.9 не реализован: `MPI_Send_init` / `Recv_init`
//! вызываются через `mpi::ffi`. Буферы лежат в `Box<[f64]>` и не меняют адрес
//! при перемещении `PersistentPair`.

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

struct Buffers {
    send: Box<[f64]>,
    recv: Box<[f64]>,
}

impl Buffers {
    fn new(len: usize) -> Self {
        Self {
            send: vec![0.0; len].into_boxed_slice(),
            recv: vec![0.0; len].into_boxed_slice(),
        }
    }

    fn validate(&self, input: &[f64], output: &[f64]) {
        assert_eq!(input.len(), self.send.len(), "длина входного буфера");
        assert_eq!(output.len(), self.recv.len(), "длина выходного буфера");
    }
}

/// Два постоянных запроса с собственными неподвижными буферами.
///
/// Все процессы заранее согласуют партнёров, метки и длины. [`exchange`]
/// завершает обмен до возврата; перемещение объекта не перемещает буферы.
pub struct PersistentPair<'ctx> {
    // Неактивные запросы освобождаются раньше памяти буферов.
    requests: Requests<'ctx, 2>,
    buffers: Buffers,
}

impl<'ctx> PersistentPair<'ctx> {
    /// Пара с одним партнёром: отправка ему и приём от него.
    pub fn new(context: &'ctx Context, peer: i32, tag: i32, len: usize) -> Self {
        Self::with_peers(context, peer, peer, tag, len)
    }

    /// Приём от `source` и отправка процессу `destination`.
    pub fn with_peers(
        context: &'ctx Context,
        source: i32,
        destination: i32,
        tag: i32,
        len: usize,
    ) -> Self {
        context.assert_thread();
        assert!(
            (0..context.size()).contains(&source),
            "ранг отправителя"
        );
        assert!(
            (0..context.size()).contains(&destination),
            "ранг получателя"
        );
        assert!(
            (0..=32767).contains(&tag),
            "метка из переносимого диапазона"
        );
        let count = i32::try_from(len).expect("число элементов не помещается в счётчик MPI");
        let mut buffers = Buffers::new(len);
        let mut requests = Requests::new(context);
        let code = unsafe {
            ffi::MPI_Send_init(
                buffers.send.as_ptr().cast(),
                count,
                f64::equivalent_datatype().as_raw(),
                destination,
                tag,
                context.world.as_raw(),
                &mut requests.handles[0],
            )
        };
        requests.registered(code);
        let code = unsafe {
            ffi::MPI_Recv_init(
                buffers.recv.as_mut_ptr().cast(),
                count,
                f64::equivalent_datatype().as_raw(),
                source,
                tag,
                context.world.as_raw(),
                &mut requests.handles[1],
            )
        };
        requests.registered(code);
        Self { requests, buffers }
    }

    /// Скопировать `input` в send-буфер, выполнить Start/Wait, записать приём в `output`.
    pub fn exchange(&mut self, input: &[f64], output: &mut [f64]) {
        self.requests.assert_inactive();
        self.buffers.validate(input, output);
        self.buffers.send.copy_from_slice(input);
        self.requests.complete();
        output.copy_from_slice(&self.buffers.recv);
    }
}
