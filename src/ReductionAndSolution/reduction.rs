//! Векторные операции решателя и разбиение диапазона по потокам.
//!
//! Модуль делит работу между потоками и считает скалярное произведение,
//! норму и `y ← y + a x` без гонки при записи.

use crate::errors::ProjectError;
use crate::errors::ProjectResult;
use crate::parallel::ParallelContext;
use rayon::prelude::*;

// Для коротких векторов не делим задачу на подзадачи внутри пула.
const MIN_PARALLEL_LEN: usize = 1024;

pub fn chunk_idx(i: usize, n: usize, nchunks: usize) -> std::ops::Range<usize> {
    let len = n.div_ceil(nchunks);
    len * i..(len * (i + 1)).min(n)
}

impl ParallelContext {
    pub fn dot(&self, a: &[f64], b: &[f64]) -> ProjectResult<f64> {
        if a.len() != b.len() {
            return Err(ProjectError::DimensionMismatch(
                "Vectors' sizes are not equal in dot".into(),
            ));
        }
        self.install(|| {
            let block = a.len().div_ceil(self.nthreads()).max(1);
            let partial =
                |(x, y): (&[f64], &[f64])| x.iter().zip(y).map(|(u, v)| u * v).sum::<f64>();
            if self.nthreads() == 1 || a.len() < MIN_PARALLEL_LEN {
                return Ok(a.chunks(block).zip(b.chunks(block)).map(partial).sum());
            }
            // Складываем частичные суммы в порядке блоков.
            let partials: Vec<_> = a
                .par_chunks(block)
                .zip(b.par_chunks(block))
                .map(partial)
                .collect();
            Ok(partials.into_iter().sum())
        })
    }

    pub fn norm(&self, a: &[f64]) -> ProjectResult<f64> {
        self.dot(a, a).map(f64::sqrt)
    }

    pub fn axpy(&self, x: &[f64], y: &mut [f64], a: f64) -> ProjectResult<()> {
        if x.len() != y.len() {
            return Err(ProjectError::DimensionMismatch(
                "Vectors' sizes are not equal in axpy".into(),
            ));
        }
        self.update(x, y, |xi, yi| yi + a * xi);
        Ok(())
    }

    pub(crate) fn combine_direction(&self, z: &[f64], p: &mut [f64], beta: f64) {
        self.update(z, p, |zi, pi| zi + beta * pi);
    }

    fn update(&self, x: &[f64], y: &mut [f64], op: impl Fn(f64, f64) -> f64 + Sync) {
        debug_assert_eq!(x.len(), y.len());
        let apply = |(xi, yi): (&f64, &mut f64)| *yi = op(*xi, *yi);
        self.install(|| {
            if self.nthreads() == 1 || x.len() < MIN_PARALLEL_LEN {
                x.iter().zip(y).for_each(apply);
            } else {
                x.par_iter().zip(y.par_iter_mut()).for_each(apply);
            }
        });
    }
}

pub fn dot(a: &[f64], b: &[f64], pool: &ParallelContext) -> ProjectResult<f64> {
    pool.dot(a, b)
}

pub fn norm(a: &[f64], pool: &ParallelContext) -> ProjectResult<f64> {
    pool.norm(a)
}

pub fn axpy(x: &[f64], y: &mut [f64], a: f64, pool: &ParallelContext) -> ProjectResult<()> {
    pool.axpy(x, y, a)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reductions_match_serial_on_empty_short_and_uneven_vectors() {
        let pool = ParallelContext::new(3).unwrap();
        let one = ParallelContext::new(1).unwrap();

        for n in [0, 1, 17, 4097] {
            let x: Vec<_> = (0..n).map(|i| (i % 31) as f64).collect();
            let mut y = vec![2.0; n];
            assert_eq!(dot(&x, &y, &pool).unwrap(), 2.0 * x.iter().sum::<f64>());
            assert_eq!(pool.norm(&x).unwrap(), norm(&x, &one).unwrap());
            axpy(&x, &mut y, -0.5, &pool).unwrap();
            assert!(x.iter().zip(y).all(|(xi, yi)| yi == 2.0 - 0.5 * xi));
            let mut p = vec![2.0; n];
            pool.combine_direction(&x, &mut p, 0.5);
            assert!(x.iter().zip(p).all(|(xi, pi)| pi == xi + 1.0));
        }
    }

    #[test]
    fn rejects_mismatched_lengths() {
        let pool = ParallelContext::new(2).unwrap();
        assert!(dot(&[], &[1.0], &pool).is_err());
        assert!(axpy(&[], &mut [1.0], 1.0, &pool).is_err());
    }

    #[test]
    fn updates_use_the_requested_pool_even_inside_another_pool() {
        let outer = ParallelContext::new(2).unwrap();
        for threads in [1, 3] {
            let pool = ParallelContext::new(threads).unwrap();
            let workers = pool.install(|| rayon::broadcast(|_| std::thread::current().id()));
            outer.install(|| {
                for n in [1, 4097] {
                    pool.update(&vec![1.0; n], &mut vec![0.0; n], |x, _| {
                        assert!(workers.contains(&std::thread::current().id()));
                        x
                    });
                }
            });
        }
    }
}
