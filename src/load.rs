//! Сборка правой части от распределённой поперечной нагрузки.
//!
//! Реализуетвклад прямоугольника площадки `e` в компоненту `r` 
//! глобального вектора силы равен `f_r += ∫_e q(x, y) · N_r(x, y) dΩ`.
//! Интеграл заменяется суммой по 16 точкам квадратуры Гаусса × Лежандра.
//!
//! Функция прибавляет к вектору `f`. Перед первым вызовом `f` должен
//! быть обнулён вызывающим. Это нужно, чтобы несколько площадок (или
//! несколько источников вкладов вообще) можно было сложить в один вектор.
use crate::basis::basis_at;
use crate::data::Patch;
use crate::errors::{ProjectError, ProjectResult};
use crate::grid::Grid;
use crate::quadrature::{N_GAUSS, W, XI};

/// Прибавить к `f` вклад распределённой нагрузки `q(x, y)` на площадке.
///
/// Параметры:
/// - `grid` — сетка; она задаёт границы прямоугольников и их размеры;
/// - `patch` — прямоугольная площадка, целиком покрытая элементами;
///   предполагается, что её края лежат на линиях сетки;
/// - `q` — функция нагрузки: по координате точки выдаёт значение `q`
///   в этой точке. Для постоянной нагрузки передавайте `|_, _| q0`;
///   для синусоидальной — замыкание с явной формулой;
/// - `f` — глобальный вектор правой части длины `grid.n_dofs()`.
///
/// Функция прибавляет к `f`, а не перезаписывает. Вектор `f` должен
/// быть обнулён вызывающим перед первым вызовом.
///
/// Возвращает ошибку, если `f.len()` не совпадает с `grid.n_dofs()`.
pub fn assemble_load(
    grid: &Grid,
    patch: Patch,
    q: impl Fn(f64, f64) -> f64,
    f: &mut [f64],
) -> ProjectResult<()> {
    if f.len() != grid.n_dofs() {
        return Err(ProjectError::InvalidArgs(format!(
            "вектор f имеет длину {}, ожидалось {} (n_dofs)",
            f.len(),
            grid.n_dofs()
        )));
    }
    
    // Посчитаем все подынтегральные веса квадратуры:
    // weight[a][b] = W[a] * W[b]. Они не зависят от прямоугольника
    // и переиспользуются для всех вкладов.
    let mut weight = [[0.0_f64; N_GAUSS]; N_GAUSS];
    
    for a in 0..N_GAUSS {
        for b in 0..N_GAUSS {
            weight[a][b] = W[a] * W[b];
        }
    }
    
    let x_lines = grid.x_lines();
    let y_lines = grid.y_lines();
    
    for i in 0..grid.n_x() {
        for j in 0..grid.n_y() {
            if !element_inside(grid, patch, i, j)? {
                continue;
            }
            
            let x0 = x_lines[i];
            let y0 = y_lines[j];
            let hx = x_lines[i + 1] - x0;
            let hy = y_lines[j + 1] - y0;
            let area = hx * hy;
            let dofs = grid.element_dofs(i, j)?;
            
            for a in 0..N_GAUSS {
                let xi = XI[a];
                let x = x0 + hx * xi;
                for b in 0..N_GAUSS {
                    let eta = XI[b];
                    let y = y0 + hy * eta;
                    
                    let q_value = q(x, y);
                    if q_value == 0.0 {
                        continue;
                    }
                    
                    let scale = weight[a][b] * area * q_value;
                    
                    let basis = basis_at(xi, eta, hx, hy);
                    for r in 0..16 {
                        f[dofs[r]] += scale * basis.n[r];
                    }
                }
            }
        }
    }
    
    Ok(())
}

/// Полностью ли прямоугольник `(i, j)` лежит внутри площадки `patch`.
///
/// Возвращает ошибку, если `(i, j)` выходит за границы сетки.
fn element_inside(grid: &Grid, patch:Patch, i: usize, j: usize) -> ProjectResult<bool> {
    if i >= grid.n_x() || j >= grid.n_y() {
        return Err(ProjectError::OutOfBounds(format!(
            "прямоугольник ({i}, {j}) вне сетки"
        )));
    }
    
    let x0 = grid.x_lines()[i];
    let y0 = grid.y_lines()[j];
    let x1 = grid.x_lines()[i + 1];
    let y1 = grid.y_lines()[j + 1];
    Ok(x0 >= patch.x0() && x1 <= patch.x1() && y0 >= patch.y0() && y1 <= patch.y1())
}

#[cfg(test)]
mod tests {
    use super::assemble_load;
    use crate::data::Data;

    /// Проверка: единственный нагруженный прямоугольник
    /// `(i=1, j=2)` с `hx = 0.3`, `hy = 0.25`, `q = 1` даёт 16 компонент
    /// с указанными значениями. Также сумма четырёх прогибных компонент
    /// должна равняться площади прямоугольника — 0.075.
    #[test]
    fn single_loaded_rectangle_matches_guide() {
        let data = Data::stage_one().expect("данные первого опыта");
        let grid = data.grid();
        let patch = data.load();
        let q = data.q();

        let mut f = vec![0.0_f64; grid.n_dofs()];
        assemble_load(grid, patch, move |_, _| q, &mut f).expect("сборка силы");

        // Ожидаемые значения из таблицы guide §18 в порядке углов
        // LL, LR, UR, UL и внутри угла w, w_x, w_y, w_xy.
        let expected: [f64; 16] = [
            0.01875, 0.0009375, 0.00078125, 0.0000390625, // LL
            0.01875, -0.0009375, 0.00078125, -0.0000390625, // LR
            0.01875, -0.0009375, -0.00078125, 0.0000390625, // UR
            0.01875, 0.0009375, -0.00078125, -0.0000390625, // UL
        ];

        // Собираем локальный вектор для прямоугольника (1, 2).
        let dofs = grid.element_dofs(1, 2).expect("индексы прямоугольника");
        for r in 0..16 {
            assert!(
                (f[dofs[r]] - expected[r]).abs() < 1e-12,
                "r = {r}: получено {}, ожидалось {}",
                f[dofs[r]],
                expected[r]
            );
        }

        // Сумма прогибных компонент = площадь нагруженного прямоугольника.
        let sum_w: f64 = (0..4).map(|k| f[dofs[4 * k]]).sum();
        assert!(
            (sum_w - 0.075).abs() < 1e-12,
            "сумма прогибных компонент = {sum_w}, ожидалось 0.075"
        );

        // Вне площадки нагрузки вектор должен остаться нулевым.
        for (idx, value) in f.iter().enumerate() {
            if !dofs.contains(&idx) {
                assert!(
                    value.abs() < 1e-15,
                    "неожиданно ненулевой компонент f[{idx}] = {value}"
                );
            }
        }
    }

    /// Обратный случай: нулевая нагрузка q ≡ 0 не должна ничего менять.
    #[test]
    fn zero_load_leaves_vector_untouched() {
        let data = Data::stage_one().expect("данные первого опыта");
        let grid = data.grid();
        let patch = data.load();

        let mut f = vec![0.0_f64; grid.n_dofs()];
        assemble_load(grid, patch, |_, _| 0.0, &mut f).expect("сборка силы");
        assert!(f.iter().all(|v| *v == 0.0));
    }

    /// Сумма всех прогибных компонент равняется интегралу q по пластине.
    /// Для первого опыта это площадь единственной нагруженной площадки.
    #[test]
    fn sum_of_w_components_is_total_load() {
        let data = Data::stage_one().expect("данные первого опыта");
        let grid = data.grid();
        let patch = data.load();
        let q = data.q();

        let mut f = vec![0.0_f64; grid.n_dofs()];
        assemble_load(grid, patch, move |_, _| q, &mut f).expect("сборка силы");

        let sum_w: f64 = f.iter().step_by(4).sum();
        let expected = (patch.x1() - patch.x0()) * (patch.y1() - patch.y0()) * q;
        assert!(
            (sum_w - expected).abs() < 1e-12,
            "сумма прогибных компонент = {sum_w}, ожидалось {expected}"
        );
    }

    /// Функция прибавляет, а не перезаписывает: два вызова на одной
    /// площадке удваивают вклад.
    #[test]
    fn repeated_call_accumulates() {
        let data = Data::stage_one().expect("данные первого опыта");
        let grid = data.grid();
        let patch = data.load();
        let q = data.q();

        let mut once = vec![0.0_f64; grid.n_dofs()];
        assemble_load(grid, patch, move |_, _| q, &mut once).expect("один вызов");

        let mut twice = vec![0.0_f64; grid.n_dofs()];
        assemble_load(grid, patch, move |_, _| q, &mut twice).expect("первый вызов");
        assemble_load(grid, patch, move |_, _| q, &mut twice).expect("второй вызов");

        for (idx, (a, b)) in once.iter().zip(twice.iter()).enumerate() {
            assert!(
                (2.0 * a - b).abs() < 1e-12,
                "компонент {idx}: один раз {a}, два раза {b}"
            );
        }
    }

    /// Вектор неверной длины отвергается.
    #[test]
    fn wrong_vector_length_is_rejected() {
        let data = Data::stage_one().expect("данные первого опыта");
        let grid = data.grid();
        let patch = data.load();
        let mut short = vec![0.0_f64; 10];
        assert!(assemble_load(grid, patch, |_, _| 1.0, &mut short).is_err());
    }
}
