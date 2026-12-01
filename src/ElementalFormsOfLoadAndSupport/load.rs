//! Сборка правой части от распределённого поперечного давления.
//!
//! Вклад прямоугольника площадки `e` в компоненту `r` глобальной силы
//! равен `f_r += ∫_e q(x, y) N_r(x, y) dΩ`. Интеграл — сумма по 16 точкам
//! Гаусса–Лежандра.
//!
//! Функция прибавляет к `f`. Вызывающий обнуляет `f` перед первым вызовом,
//! чтобы несколько площадок сложились в один вектор.
use crate::BfsAndGeometry::bfs::{GAUSS_POINTS, GAUSS_WEIGHTS, N_GAUSS, basis_at};
use crate::ElementalFormsOfLoadAndSupport::parallel::parallel_accumulate;
use crate::data::{Patch, element_inside};
use crate::errors::{ProjectError, ProjectResult};
use crate::grid::Grid;

/// Прибавить вклад прямоугольника `(i, j)` в локальный буфер `target`.
///
/// Вызывающий гарантирует `i < n_x` и `j < n_y`. Функция используется
/// и последовательно, и параллельно.
fn accumulate_element_load<F: Fn(f64, f64) -> f64>(
    grid: &Grid,
    q: &F,
    i: usize,
    j: usize,
    target: &mut [f64],
) -> ProjectResult<()> {
    let x0 = grid.x_lines()[i];
    let y0 = grid.y_lines()[j];
    let hx = grid.h_xi(i)?;
    let hy = grid.h_yi(j)?;
    let area = hx * hy;
    let dofs = grid.element_dofs(i, j)?;

    for a in 0..N_GAUSS {
        let xi = GAUSS_POINTS[a];
        let x = x0 + hx * xi;
        for b in 0..N_GAUSS {
            let eta = GAUSS_POINTS[b];
            let y = y0 + hy * eta;
            let q_value = q(x, y);
            if q_value == 0.0 {
                continue;
            }
            let scale = GAUSS_WEIGHTS[a] * GAUSS_WEIGHTS[b] * area * q_value;
            let basis = basis_at(xi, eta, hx, hy)?;
            for r in 0..16 {
                target[dofs[r]] += scale * basis.n[r];
            }
        }
    }
    Ok(())
}

/// assemble_load(grid, patch, q, f) -> Result<(), ProjectError>
///
/// Прибавить согласованную нагрузку от поперечного давления к `f`.
///
/// # Arguments
/// - `grid`: тензорная сетка. Её линии ограничивают прямоугольники.
/// - `patch`: прямоугольник нагрузки. Края лежат на линиях сетки.
/// - `q`: давление в точке `(x, y)`. Постоянное давление — `|_, _| q0`.
/// - `f`: глобальный вектор нагрузки длины `grid.n_dofs()`.
///
/// # Description
/// Обходятся только прямоугольники внутри `patch`. На каждом `q` берётся
/// в точках Гаусса и сворачивается с базисом. Результат прибавляется к `f`.
/// Вызывающий обнуляет `f` перед первым вызовом. Четыре компоненты узла
/// остаются в порядке `w`, `w_x`, `w_y`, `w_xy`.
///
/// # Returns
/// - `()`: `f` получил нагрузку. Ошибка возвращается, если
///   `f.len()` не равно `grid.n_dofs()`.
///
/// # Example
/// ```
/// use plate_bending::ElementalFormsOfLoadAndSupport::load::assemble_load;
/// use plate_bending::data::Data;
///
/// let data = Data::stage_one().unwrap();
/// let q = data.q();
/// let mut f = vec![0.0; data.grid().n_dofs()];
/// assemble_load(data.grid(), data.load(), move |_, _| q, &mut f).unwrap();
/// assert!(f.iter().any(|value| *value != 0.0));
/// ```
pub fn assemble_load<F: Fn(f64, f64) -> f64 + Sync>(
    grid: &Grid,
    patch: Patch,
    q: F,
    f: &mut [f64],
) -> ProjectResult<()> {
    if f.len() != grid.n_dofs() {
        return Err(ProjectError::InvalidArgs(format!(
            "вектор f имеет длину {}, ожидалось {} (n_dofs)",
            f.len(),
            grid.n_dofs()
        )));
    }

    // Собираем список элементов, попадающих в площадку.
    // Обход последовательный — это только проверка индексов
    // и принадлежности, без численных операций.
    let mut elements: Vec<(usize, usize)> = Vec::new();
    for i in 0..grid.n_x() {
        for j in 0..grid.n_y() {
            if element_inside(grid, patch, i, j)? {
                elements.push((i, j));
            }
        }
    }

    // Параллельно накапливаем вклады в локальные буферы,
    // затем складываем их с содержимым `f`.
    let partial = parallel_accumulate(&elements, grid.n_dofs(), |i, j, acc| {
        accumulate_element_load(grid, &q, i, j, acc)
    })?;

    for (x, y) in f.iter_mut().zip(partial.iter()) {
        *x += y;
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::assemble_load;
    use crate::data::Data;

    /// Единственный нагруженный прямоугольник `(i=1, j=2)` с `hx = 0.3`,
    /// `hy = 0.25` и `q = 1` даёт перечисленные 16 компонент. Сумма четырёх
    /// компонент прогиба равна площади прямоугольника, 0.075.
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
            0.01875,
            0.0009375,
            0.00078125,
            0.0000390625, // LL
            0.01875,
            -0.0009375,
            0.00078125,
            -0.0000390625, // LR
            0.01875,
            -0.0009375,
            -0.00078125,
            0.0000390625, // UR
            0.01875,
            0.0009375,
            -0.00078125,
            -0.0000390625, // UL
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

    /// Нулевая нагрузка `q ≡ 0` ничего не меняет.
    #[test]
    fn zero_load_leaves_vector_untouched() {
        let data = Data::stage_one().expect("данные первого опыта");
        let grid = data.grid();
        let patch = data.load();

        let mut f = vec![0.0_f64; grid.n_dofs()];
        assemble_load(grid, patch, |_, _| 0.0, &mut f).expect("сборка силы");
        assert!(f.iter().all(|v| *v == 0.0));
    }

    /// Сумма всех компонент прогиба равна интегралу `q`.
    /// В первом опыте это площадь единственной нагруженной площадки.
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

    /// Функция прибавляет, а не перезаписывает: два вызова на одной площадке
    /// удваивают вклад.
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
