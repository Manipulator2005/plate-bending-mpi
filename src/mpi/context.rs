//! Среда MPI и согласование решений всех процессов.

use mpi::Threading;
use mpi::collective::SystemOperation;
use mpi::environment::Universe;
use mpi::topology::SimpleCommunicator;
use mpi::traits::*;
use std::marker::PhantomData;
use std::rc::Rc;
use std::thread::{self, ThreadId};

/// MPI не удалось инициализировать или запрошенный уровень потоков недоступен.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Unavailable(pub &'static str);

/// Владелец среды MPI. Его удаление завершает MPI, поэтому файлы закрываются раньше.
pub struct Context {
    pub(crate) world: SimpleCommunicator,
    provided: Threading,
    initiating_thread: ThreadId,
    _universe: Universe,
    _confined: PhantomData<Rc<()>>,
}

impl Context {
    /// Инициализировать MPI. Дальнейшие вызовы делает только этот поток.
    ///
    /// Уровень `Funneled`: рабочие потоки Rayon считают, но MPI не вызывают.
    pub fn initialize() -> Result<Self, Unavailable> {
        let (universe, provided) = mpi::initialize_with_threading(Threading::Funneled)
            .ok_or(Unavailable("MPI уже инициализирован"))?;
        let world = universe.world();
        let enough = i32::from(provided >= Threading::Funneled);
        let mut all_enough = 0;
        world.all_reduce_into(&enough, &mut all_enough, SystemOperation::min());
        if all_enough == 0 {
            return Err(Unavailable("MPI не предоставляет уровень потоков Funneled"));
        }
        Ok(Self {
            world,
            provided,
            initiating_thread: thread::current().id(),
            _universe: universe,
            _confined: PhantomData,
        })
    }

    pub(crate) fn assert_thread(&self) {
        assert_eq!(
            self.initiating_thread,
            thread::current().id(),
            "MPI вызван из другого потока"
        );
    }

    pub fn rank(&self) -> i32 {
        self.assert_thread();
        self.world.rank()
    }

    pub fn size(&self) -> i32 {
        self.assert_thread();
        self.world.size()
    }

    pub fn provided(&self) -> Threading {
        self.provided
    }

    /// Дождаться всех процессов. Нужен, чтобы отделить счёт от ожидания обмена.
    pub fn barrier(&self) {
        self.assert_thread();
        self.world.barrier();
    }

    /// Сумма `value` по всем процессам.
    pub fn allreduce_sum(&self, value: f64) -> f64 {
        self.assert_thread();
        let local = [value];
        let mut total = [0.0];
        self.world
            .all_reduce_into(&local, &mut total, SystemOperation::sum());
        total[0]
    }

    /// Продолжать коллективную операцию `operation`, только если у всех `valid`.
    ///
    /// Разные номера операций или хотя бы один `valid == false` останавливают все процессы.
    pub fn agree(&self, operation: i32, valid: bool) {
        self.assert_thread();
        let local = [operation, i32::from(valid)];
        let mut lo = [0; 2];
        let mut hi = [0; 2];
        self.world
            .all_reduce_into(&local, &mut lo, SystemOperation::min());
        self.world
            .all_reduce_into(&local, &mut hi, SystemOperation::max());
        if lo[0] != hi[0] || lo[1] == 0 {
            if self.rank() == 0 {
                eprintln!("plate MPI reject operation={operation}");
            }
            self.abort(92);
        }
    }

    pub fn abort(&self, code: i32) -> ! {
        self.world.abort(code)
    }

    pub(crate) fn check(&self, code: i32) {
        if code != mpi::ffi::MPI_SUCCESS as i32 {
            self.abort(code);
        }
    }
}

impl Drop for Context {
    fn drop(&mut self) {
        if thread::panicking() {
            self.abort(90);
        }
    }
}
