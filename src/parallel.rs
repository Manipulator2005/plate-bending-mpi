//! Отдельный пул Rayon для повторных локальных вычислений.

use rayon::{ThreadPool, ThreadPoolBuilder};

use crate::errors::{ProjectError, ProjectResult};

/// Владеет рабочими потоками до удаления контекста.
pub struct ParallelContext {
    pool: ThreadPool,
}

impl ParallelContext {
    /// Создать пул заданного размера, не меняя глобальный пул Rayon.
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
        Ok(Self { pool })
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
}
