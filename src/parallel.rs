//! Отдельный пул Rayon для повторных локальных вычислений.

use rayon::{ThreadPool, ThreadPoolBuilder};

use crate::errors::{ProjectError, ProjectResult};

/// Владеет рабочими потоками до удаления контекста.
pub struct ParallelContext {
    pool: ThreadPool,
}

impl ParallelContext {
    /// Создать пул заданного размера, не меняя глобальный пул Rayon.
    /// На Linux потоки закрепляются за разрешёнными логическими CPU по кругу.
    pub fn new(nthreads: usize) -> ProjectResult<Self> {
        if !(1..=rayon::max_num_threads()).contains(&nthreads) {
            return Err(ProjectError::InvalidArgs(format!(
                "недопустимое число потоков Rayon: {nthreads}"
            )));
        }
        let pool = ThreadPoolBuilder::new()
            .num_threads(nthreads)
            .build()
            .map_err(std::io::Error::other)?;
        #[cfg(target_os = "linux")]
        Self::pin_workers(&pool)?;
        Ok(Self { pool })
    }

    #[cfg(target_os = "linux")]
    fn pin_workers(pool: &ThreadPool) -> ProjectResult<()> {
        // Читаем маску вызывающего потока с учётом ограничений MPI и планировщика.
        let cores = core_affinity::get_core_ids()
            .filter(|cores| !cores.is_empty())
            .ok_or_else(|| std::io::Error::other("Не удалось определить доступные CPU"))?;

        let results = pool.broadcast(|worker| {
            let index = worker.index();
            let core = cores[index % cores.len()];
            if core_affinity::set_for_current(core) {
                Ok(())
            } else {
                Err(std::io::Error::other(format!(
                    "Не удалось закрепить поток Rayon {index} за CPU {}",
                    core.id
                )))
            }
        });
        for result in results {
            result?;
        }
        Ok(())
    }

    /// Число рабочих потоков в пуле.
    pub fn nthreads(&self) -> usize {
        self.pool.current_num_threads()
    }

    /// Выполнить операцию и её вложенные задачи Rayon в этом пуле.
    pub fn install<R: Send>(&self, work: impl FnOnce() -> R + Send) -> R {
        self.pool.install(work)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_invalid_sizes() {
        for n in [0, usize::MAX] {
            assert!(matches!(
                ParallelContext::new(n),
                Err(ProjectError::InvalidArgs(_))
            ));
        }
    }

    #[test]
    fn reuses_workers_between_calls() {
        let pool = ParallelContext::new(2).unwrap();
        assert_eq!(pool.nthreads(), 2);
        let workers = || pool.install(|| rayon::broadcast(|_| std::thread::current().id()));
        let first = workers();
        assert_eq!(first.len(), 2);
        assert_ne!(first[0], first[1]);
        assert_eq!(first, workers());
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn pins_workers_without_changing_caller_affinity() {
        let cores = core_affinity::get_core_ids().unwrap();
        let pool = ParallelContext::new(3).unwrap();
        for _ in 0..2 {
            pool.pool.broadcast(|worker| {
                let expected = cores[worker.index() % cores.len()];
                assert_eq!(core_affinity::get_core_ids().unwrap(), [expected]);
            });
        }
        assert_eq!(core_affinity::get_core_ids().unwrap(), cores);
    }
}
