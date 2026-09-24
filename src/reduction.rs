use crate::errors::ProjectError;
use crate::errors::ProjectResult;

pub fn chunk_idx(i: usize, n: usize, nchunks: usize) -> impl Iterator<Item = usize> {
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
