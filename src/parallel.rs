//! Отдельный пул Rayon для повторных локальных вычислений.

use rayon::{ThreadPool, ThreadPoolBuilder};
use std::sync::Arc;

use crate::errors::{ProjectError, ProjectResult};

/// Владеет рабочими потоками до удаления контекста.
#[derive(Clone)]
pub struct ParallelContext {
    pool: Arc<ThreadPool>,
}

impl ParallelContext {
    /// Создать пул заданного размера, не меняя глобальный пул Rayon.
    /// На Linux потоки закрепляются за отдельными физическими ядрами, если их хватает.
    pub fn new(nthreads: usize) -> ProjectResult<Self> {
        if !(1..=rayon::max_num_threads()).contains(&nthreads) {
            return Err(ProjectError::InvalidArgs(format!(
                "недопустимое число потоков Rayon: {nthreads}"
            )));
        }
        let pool = ThreadPoolBuilder::new()
            .num_threads(nthreads)
            .thread_name(|chunk| format!("plate-chunk-{chunk}"))
            .build()
            .map_err(std::io::Error::other)?;
        #[cfg(target_os = "linux")]
        Self::pin_workers(&pool)?;
        Ok(Self {
            pool: Arc::new(pool),
        })
    }

    #[cfg(target_os = "linux")]
    fn pin_workers(pool: &ThreadPool) -> ProjectResult<()> {
        // Читаем маску вызывающего потока с учётом ограничений MPI и планировщика.
        let cores = chunk_cores(pool.current_num_threads())?;
        let results = pool.broadcast(|worker| {
            let index = worker.index();
            let core = cores[index % cores.len()];
            if core_affinity::set_for_current(core) && observed_cpu() == Some(core.id) {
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

    /// Один вызов на каждом из первых count потоков. Индекс закреплён за буфером.
    pub(crate) fn on_chunks<T: Send>(
        &self,
        count: usize,
        work: impl Fn(usize) -> ProjectResult<T> + Sync,
    ) -> ProjectResult<Vec<T>> {
        if count > self.nthreads() {
            return Err(ProjectError::InvalidArgs(
                "слишком много кусков для пула".into(),
            ));
        }
        self.pool
            .broadcast(|worker| {
                let i = worker.index();
                (i < count).then(|| {
                    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| work(i)))
                        .unwrap_or_else(|_| {
                            Err(ProjectError::Numerical(
                                "рабочий поток завершился паникой".into(),
                            ))
                        })
                })
            })
            .into_iter()
            .flatten()
            .collect()
    }

    #[cfg(target_os = "linux")]
    pub(crate) fn cpus(&self, count: usize) -> ProjectResult<Vec<usize>> {
        self.on_chunks(count, |_| {
            observed_cpu()
                .ok_or_else(|| ProjectError::InvalidArgs("не удалось определить CPU".into()))
        })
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

#[cfg(target_os = "linux")]
unsafe extern "C" {
    /// Логический процессор, на котором сейчас выполняется поток, или `-1`.
    safe fn sched_getcpu() -> std::ffi::c_int;
}

/// Номер процессора по данным ОС.
///
/// Закрепление только запрещает остальные процессоры: поток может ещё
/// работать на старом. `yield_now` отдаёт системе остаток текущего кванта.
/// Когда она возвращает поток к работе, он уже стоит на разрешённом
/// процессоре, и только тогда спрашивается номер.
#[cfg(target_os = "linux")]
fn observed_cpu() -> Option<usize> {
    for _ in 0..1000 {
        std::thread::yield_now();
        if let Ok(cpu) = usize::try_from(sched_getcpu()) {
            return Some(cpu);
        }
    }
    None
}

/// Номера из списка процессоров ядра Linux вида `0-3,32-35`.
#[cfg(any(target_os = "linux", test))]
fn parse_cpu_list(text: &str) -> Option<Vec<usize>> {
    let mut cpus = Vec::new();
    for part in text.trim().split(',').filter(|part| !part.is_empty()) {
        match part.split_once('-') {
            Some((first, last)) => cpus.extend(first.parse::<usize>().ok()?..=last.parse().ok()?),
            None => cpus.push(part.parse().ok()?),
        }
    }
    Some(cpus)
}

/// Логические процессоры того же физического ядра, что и `cpu`, включая его самого.
#[cfg(target_os = "linux")]
fn thread_siblings(cpu: usize) -> Option<Vec<usize>> {
    let path = format!("/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list");
    parse_cpu_list(&std::fs::read_to_string(path).ok()?)
}

/// По одному логическому процессору на физическое ядро: первый из маски процесса.
/// Процессор, о соседях которого ОС не сообщает, считается отдельным ядром.
#[cfg(target_os = "linux")]
fn one_per_core(logical: &[core_affinity::CoreId]) -> Vec<core_affinity::CoreId> {
    let mut taken = std::collections::HashSet::new();
    logical
        .iter()
        .copied()
        .filter(|core| {
            let siblings = thread_siblings(core.id).unwrap_or_else(|| vec![core.id]);
            let first = siblings.into_iter().min().unwrap_or(core.id);
            taken.insert(first)
        })
        .collect()
}

/// Процессоры для кусков. Если физических ядер в маске хватает на все куски,
/// каждый кусок получает своё ядро; иначе берутся все логические процессоры маски.
#[cfg(target_os = "linux")]
fn chunk_cores(chunk_count: usize) -> ProjectResult<Vec<core_affinity::CoreId>> {
    let mut logical = core_affinity::get_core_ids()
        .filter(|cores| !cores.is_empty())
        .ok_or_else(|| ProjectError::InvalidArgs("нет доступных логических процессоров".into()))?;
    logical.sort_by_key(|core| core.id);
    let physical = one_per_core(&logical);
    Ok(if physical.len() >= chunk_count {
        physical
    } else {
        logical
    })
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
        let caller = core_affinity::get_core_ids().unwrap();
        let cores = chunk_cores(3).unwrap();
        let pool = ParallelContext::new(3).unwrap();
        for _ in 0..2 {
            pool.pool.broadcast(|worker| {
                let expected = cores[worker.index() % cores.len()];
                assert_eq!(core_affinity::get_core_ids().unwrap(), [expected]);
            });
        }
        assert_eq!(core_affinity::get_core_ids().unwrap(), caller);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn chunks_sit_on_distinct_cores_when_available() {
        let pool = ParallelContext::new(2).unwrap();
        let cpus = pool.cpus(2).unwrap();
        assert_eq!(cpus.len(), 2);
        let logical = core_affinity::get_core_ids().unwrap();
        if one_per_core(&logical).len() >= 2 {
            let ids = cpus
                .into_iter()
                .map(|id| core_affinity::CoreId { id })
                .collect::<Vec<_>>();
            assert_eq!(one_per_core(&ids).len(), 2);
        }
    }

    #[test]
    fn cpu_lists_are_read_like_the_kernel_writes_them() {
        assert_eq!(parse_cpu_list("0,32\n"), Some(vec![0, 32]));
        assert_eq!(parse_cpu_list("0-2,32-33"), Some(vec![0, 1, 2, 32, 33]));
        assert_eq!(parse_cpu_list("5"), Some(vec![5]));
        assert_eq!(parse_cpu_list("0-x"), None);
    }

    #[test]
    fn panic_in_a_chunk_becomes_an_error() {
        let pool = ParallelContext::new(2).unwrap();
        let result = pool.on_chunks(2, |chunk| {
            if chunk == 1 {
                panic!("кусок 1");
            }
            Ok(chunk)
        });
        assert!(matches!(result, Err(ProjectError::Numerical(_))));
    }
}
