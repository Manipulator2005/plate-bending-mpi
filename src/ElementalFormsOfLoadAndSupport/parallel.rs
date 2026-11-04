//! Параллельная сборка по элементам через Rayon.
//!
//! 1. Список элементов режется на куски — по одному на поток.
//! 2. У каждого куска свой локальный вектор длины `n_dofs`, изначально нулевой.
//! 3. Кусок прибавляет вклады своих элементов только в свой вектор.
//! 4. Локальные векторы складываются почленно.
//!
//! Это исключает гонку при записи в общий вектор и делает результат
//! детерминированным с точностью до перестановки слагаемых внутри
//! суммирования с плавающей запятой.
use crate::errors::ProjectResult;
use rayon::prelude::*;

/// Параллельно накопить вклады элементов в вектор длины `n_dofs`.
///
/// Параметры:
/// - `elements` — список пар `(i, j)` элементов, которые нужно обработать;
/// - `n_dofs` — длина итогового вектора (полное число DOF);
/// - `accumulate` — функция, добавляющая вклад одного элемента `(i, j)`
///   в переданный ей локальный буфер.
///
/// Возвращает сумму локальных буферов всех потоков. Порядок обхода
/// элементов не гарантируется, но итог не зависит от него
/// (суммирование ассоциативно, отличие — только в последнем разряде
/// из-за неассоциативности сложения `f64`).
pub fn parallel_accumulate<F>(
    elements: &[(usize, usize)],
    n_dofs: usize,
    accumulate: F,
) -> ProjectResult<Vec<f64>>
where
    F: Fn(usize, usize, &mut [f64]) -> ProjectResult<()> + Sync + Send,
{
    if elements.is_empty() {
        return Ok(vec![0.0_f64; n_dofs]);
    }
    elements
        .par_iter()
        .try_fold(
            || vec![0.0_f64; n_dofs],
            |mut acc, &(i, j)| -> ProjectResult<Vec<f64>> {
                accumulate(i, j, &mut acc)?;
                Ok(acc)
            },
        )
        .try_reduce(
            || vec![0.0_f64; n_dofs],
            |mut a, b| -> ProjectResult<Vec<f64>> {
                for (x, y) in a.iter_mut().zip(b.iter()) {
                    *x += y;
                }
                Ok(a)
            },
        )
}

#[cfg(test)]
mod tests {
    use super::parallel_accumulate;
    use crate::ElementalFormsOfLoadAndSupport::bc::hinge_mask;
    use crate::data::Data;
    use crate::BfsAndGeometry::bending::{bending_action, bending_diagonal};
    use crate::ElementalFormsOfLoadAndSupport::load::assemble_load;
    use crate::ElementalFormsOfLoadAndSupport::support::{support_action, support_diagonal};
    use rayon::ThreadPoolBuilder;

    /// Максимальное поэлементное относительное отличие двух векторов.
    fn max_rel_diff(a: &[f64], b: &[f64]) -> f64 {
        a.iter()
            .zip(b.iter())
            .map(|(x, y)| {
                let d = (x - y).abs();
                let n = x.abs().max(y.abs()).max(1.0);
                d / n
            })
            .fold(0.0_f64, f64::max)
    }

    /// Прогнать замыкание в пуле с заданным числом потоков.
    ///
    /// `T: Send` — потому что `install` возвращает результат
    /// из пула в вызывающий поток, а всё, что переезжает между
    /// потоками, должно быть `Send`.
    fn in_pool<T: Send, F: FnOnce() -> T + Send>(n_threads: usize, body: F) -> T {
        ThreadPoolBuilder::new()
            .num_threads(n_threads)
            .build()
            .expect("пул Rayon")
            .install(body)
    }

    /// `assemble_load` даёт одинаковый результат при 1 и 4 потоках.
    #[test]
    fn assemble_load_serial_vs_parallel() {
        let data = Data::stage_one().unwrap();
        let grid = data.grid();
        let n = grid.n_dofs();
        let q_value = data.q();
        let load = data.load();

        let f1 = in_pool(1, || {
            let mut f = vec![0.0_f64; n];
            assemble_load(grid, load, move |_, _| q_value, &mut f).unwrap();
            f
        });
        let f4 = in_pool(4, || {
            let mut f = vec![0.0_f64; n];
            assemble_load(grid, load, move |_, _| q_value, &mut f).unwrap();
            f
        });

        let diff = max_rel_diff(&f1, &f4);
        assert!(diff < 1e-7, "assemble_load: отличие {diff}");
    }

    /// `support_action` даёт одинаковый результат при 1 и 4 потоках.
    #[test]
    fn support_action_serial_vs_parallel() {
        let data = Data::stage_one().unwrap();
        let grid = data.grid();
        let n = grid.n_dofs();
        let pillow = data.pillow();
        let ks = data.ks();

        let u: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.37).sin()).collect();

        let v1 = in_pool(1, || {
            let mut v = vec![0.0_f64; n];
            support_action(grid, pillow, ks, &u, &mut v).unwrap();
            v
        });
        let v4 = in_pool(4, || {
            let mut v = vec![0.0_f64; n];
            support_action(grid, pillow, ks, &u, &mut v).unwrap();
            v
        });

        let diff = max_rel_diff(&v1, &v4);
        assert!(diff < 1e-7, "support_action: отличие {diff}");
    }

    /// `support_diagonal` даёт одинаковую диагональ при 1 и 4 потоках.
    #[test]
    fn support_diagonal_serial_vs_parallel() {
        let data = Data::stage_one().unwrap();
        let grid = data.grid();
        let n = grid.n_dofs();
        let pillow = data.pillow();
        let ks = data.ks();

        let d1 = in_pool(1, || {
            let mut d = vec![0.0_f64; n];
            support_diagonal(grid, pillow, ks, &mut d).unwrap();
            d
        });
        let d4 = in_pool(4, || {
            let mut d = vec![0.0_f64; n];
            support_diagonal(grid, pillow, ks, &mut d).unwrap();
            d
        });

        let diff = max_rel_diff(&d1, &d4);
        assert!(diff < 1e-7, "support_diagonal: отличие {diff}");
    }

    /// `bending_action` даёт одинаковый результат при 1 и 4 потоках.
    #[test]
    fn bending_action_serial_vs_parallel() {
        let data = Data::stage_one().unwrap();
        let grid = data.grid();
        let n = grid.n_dofs();
        let d = data.flexural();
        let nu = data.nu();

        let u: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.41).sin()).collect();

        let v1 = in_pool(1, || {
            let mut v = vec![0.0_f64; n];
            bending_action(grid, d, nu, &u, &mut v, 1).unwrap();
            v
        });
        let v4 = in_pool(4, || {
            let mut v = vec![0.0_f64; n];
            bending_action(grid, d, nu, &u, &mut v, 4).unwrap();
            v
        });

        let diff = max_rel_diff(&v1, &v4);
        assert!(diff < 1e-7, "bending_action: отличие {diff}");
    }

    /// `bending_diagonal` даёт одинаковую диагональ при 1 и 4 потоках.
    #[test]
    fn bending_diagonal_serial_vs_parallel() {
        let data = Data::stage_one().unwrap();
        let grid = data.grid();
        let n = grid.n_dofs();
        let d = data.flexural();
        let nu = data.nu();

        let diag1 = in_pool(1, || {
            let mut x = vec![0.0_f64; n];
            bending_diagonal(grid, d, nu, &mut x, 1).unwrap();
            x
        });
        let diag4 = in_pool(4, || {
            let mut x = vec![0.0_f64; n];
            bending_diagonal(grid, d, nu, &mut x, 4).unwrap();
            x
        });

        let diff = max_rel_diff(&diag1, &diag4);
        assert!(diff < 1e-7, "bending_diagonal: отличие {diff}");
    }

    /// Помощник `parallel_accumulate` не портит результат для пустого
    /// списка: возвращает нулевой вектор нужной длины.
    #[test]
    fn parallel_accumulate_handles_empty() {
        let result = parallel_accumulate(&[], 5, |_, _, _| Ok(())).unwrap();
        assert_eq!(result.len(), 5);
        assert!(result.iter().all(|x| *x == 0.0));
    }

    /// Помощник `parallel_accumulate` суммирует вклады в правильные
    /// позиции. Синтетический пример без геометрии.
    #[test]
    fn parallel_accumulate_sums_contributions() {
        let elements = vec![(0, 0), (1, 0), (2, 0), (3, 0)];
        let result = parallel_accumulate(&elements, 4, |i, _j, acc| {
            acc[i] += 1.0 + i as f64;
            Ok(())
        }).unwrap();
        let expected = vec![1.0, 2.0, 3.0, 4.0];
        for (a, b) in result.iter().zip(expected.iter()) {
            assert!((a - b).abs() < 1e-15);
        }
    }

    /// Косвенная проверка, что `hinge_mask` не зависит от потока.
    /// Не относится к parallel_accumulate, но фиксирует инвариант.
    #[test]
    fn hinge_mask_is_thread_independent() {
        let data = Data::stage_one().unwrap();
        let grid = data.grid();
        let m1 = in_pool(1, || hinge_mask(grid));
        let m4 = in_pool(4, || hinge_mask(grid));
        assert_eq!(m1.free, m4.free);
        assert_eq!(m1.fixed, m4.fixed);
    }
}
