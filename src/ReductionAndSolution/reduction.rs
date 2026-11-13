//! Solver vector operations and splitting a range across threads.
//!
//! The module divides work between threads and computes a dot product,
//! a norm and `y ← y + a x` without a write race.

use crate::errors::ProjectError;
use crate::errors::ProjectResult;

pub fn chunk_idx(i: usize, n: usize, nchunks: usize) -> std::ops::Range<usize> {
    let len = n.div_ceil(nchunks);
    len * i..(len * (i + 1)).min(n)
}

pub fn dot(a: &[f64], b: &[f64], nthreads: usize) -> ProjectResult<f64> {
    if a.len() != b.len() {
        return Err(ProjectError::DimensionMismatch(
            "Vectors' sizes are not equal in dot".into(),
        ));
    }
    let mut partials = vec![0.0; nthreads];
    std::thread::scope(|s| {
        for (i, slot) in partials.iter_mut().enumerate() {
            s.spawn(move || {
                let mut sum = 0.0;
                for j in chunk_idx(i, a.len(), nthreads) {
                    sum += a[j] * b[j];
                }
                *slot = sum;
            });
        }
    });
    Ok(partials.into_iter().sum())
}

pub fn norm(a: &[f64], nthreads: usize) -> ProjectResult<f64> {
    let dot = dot(a, a, nthreads)?;
    Ok(dot.sqrt())
}

pub fn axpy(x: &[f64], y: &mut [f64], a: f64, nthreads: usize) -> ProjectResult<()> {
    if x.len() != y.len() {
        return Err(ProjectError::DimensionMismatch(
            "Vectors' sizes are not equal in axpy".into(),
        ));
    }
    std::thread::scope(|s| {
        for (i, slot) in y.chunks_mut(x.len().div_ceil(nthreads)).enumerate() {
            let x = &x[chunk_idx(i, x.len(), nthreads)];
            s.spawn(move || {
                for (xi, yi) in x.iter().zip(slot.iter_mut()) {
                    *yi += a * xi;
                }
            });
        }
    });
    Ok(())
}
