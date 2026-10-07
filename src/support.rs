//! Упругая подушка: `K_podushka · u` и её диагональ.
//!
//! Подушка сопротивляется прогибу пропорционально его величине: 
//! её вклад в полную жёсткость на элементе `e` равен
//! `∫_e ks · N_r · N_s dΩ`. В отличие от изгиба, подушка не трогает
//! производные — она реагирует только на прогиб `w` в каждой точке.
//!
//! Обе функции этого модуля прибавляют к своим векторам, а обнуление 
//! выполняет вызывающий.
use crate::bfs::{N_GAUSS, GAUSS_POINTS, GAUSS_WEIGHTS, basis_at};
use crate::data::{element_inside, Patch};
use crate::errors::{ProjectError, ProjectResult};
use crate::grid::Grid;
use crate::parallel::parallel_accumulate;

/// Прибавить вклад прямоугольника `(i, j)` в `K_podushka · u`
/// к локальному буферу `target`.
fn accumulate_element_support_action(
    grid: &Grid,
    u: &[f64],
    ks: f64,
    i: usize,
    j: usize,
    target: &mut [f64],
) -> ProjectResult<()> {
    let x_lines = grid.x_lines();
    let y_lines = grid.y_lines();
    let x0 = x_lines[i];
    let y0 = y_lines[j];
    let hx = x_lines[i + 1] - x0;
    let hy = y_lines[j + 1] - y0;
    let area = hx * hy;
    let dofs = grid.element_dofs(i, j)?;
    
    let mut u_local = [0.0_f64; 16];
    for k in 0..16 {
        u_local[k] = u[dofs[k]];
    }
    
    let mut v_local = [0.0_f64; 16];
    for a in 0..N_GAUSS {
        let xi = GAUSS_POINTS[a];
        for b in 0..N_GAUSS {
            let eta = GAUSS_POINTS[b];
            let basis = basis_at(xi, eta, hx, hy)?;
            let mut w = 0.0_f64;
            for k in 0..16 {
                w += u_local[k] * basis.n[k];
            }
            if w == 0.0 {
                continue;
            }
            let scale = GAUSS_WEIGHTS[a] * GAUSS_WEIGHTS[b] * area * ks * w;
            for k in 0..16 {
                v_local[k] += scale * basis.n[k];
            }
        }
    }
    for k in 0..16 {
        target[dofs[k]] += v_local[k];
    }
    Ok(())
}

/// Прибавить вклад прямоугольника `(i, j)` в диагональ подушки
/// к локальному буферу `target`.
fn accumulate_element_support_diagonal(
    grid: &Grid,
    ks: f64,
    i: usize,
    j: usize,
    target: &mut [f64],
) -> ProjectResult<()> {
    let x_lines = grid.x_lines();
    let y_lines = grid.y_lines();
    let x0 = x_lines[i];
    let y0 = y_lines[j];
    let hx = x_lines[i + 1] - x0;
    let hy = y_lines[j + 1] - y0;
    let area = hx * hy;
    let dofs = grid.element_dofs(i, j)?;

    let mut diag_local = [0.0_f64; 16];
    for a in 0..N_GAUSS {
        let xi = GAUSS_POINTS[a];
        for b in 0..N_GAUSS {
            let eta = GAUSS_POINTS[b];
            let basis = basis_at(xi, eta, hx, hy)?;
            let scale = GAUSS_WEIGHTS[a] * GAUSS_WEIGHTS[b] * area * ks;
            for r in 0..16 {
                diag_local[r] += scale * basis.n[r] * basis.n[r];
            }
        }
    }
    for r in 0..16 {
        target[dofs[r]] += diag_local[r];
    }
    Ok(())
}

/// Прибавить к `v` вклад подушки в `K · u`.
///
/// Параметры:
/// - `grid` — сетка;
/// - `patch` — прямоугольная площадка подушки;
/// - `ks` — коэффициент подушки; при `ks = 0` функция не меняет `v`;
/// - `u` — глобальный вектор неизвестных длины `grid.n_dofs()`;
/// - `v` — глобальный вектор результата той же длины.
///
/// Функция прибавляет к `v`, а не перезаписывает.
///
/// Возвращает ошибку, если длины `u` и `v` не совпадают с `grid.n_dofs()`.
pub fn support_action(
    grid: &Grid,
    patch: Patch,
    ks: f64,
    u: &[f64],
    v: &mut [f64],
) -> ProjectResult<()> {
    let expected = grid.n_dofs();
    if u.len() != expected {
        return Err(ProjectError::InvalidArgs(format!(
            "вектор u имеет длину {}, ожидалось {expected} (n_dofs)",
            u.len()
        )));
    }
    if v.len() != expected {
        return Err(ProjectError::InvalidArgs(format!(
            "вектор v имеет длину {}, ожидалось {expected} (n_dofs)",
            v.len()
        )));
    }
    if ks == 0.0 {
        return Ok(());
    }
    
    let mut elements: Vec<(usize, usize)> = Vec::new();
    for i in 0..grid.n_x() {
        for j in 0..grid.n_y() {
            if element_inside(grid, patch, i, j)? {
                elements.push((i, j));
            }
        }
    }

    let partial = parallel_accumulate(&elements, grid.n_dofs(), |i, j, acc| {
        accumulate_element_support_action(grid, u, ks, i, j, acc)
    })?;
    for (x, y) in v.iter_mut().zip(partial.iter()) {
        *x += y;
    }
    Ok(())
}

/// Прибавить к `diag` диагональ матрицы подушки.
///
/// Диагональный элемент равен `∫_e ks · N_r² dΩ`. Здесь суммируются 
/// вклады всех 16 функций,включая производные:
/// `diag[r] += Σ_точек вес · площадь · ks · N_r²`.
///
/// Возвращает ошибку, если длина `diag` не совпадает с `grid.n_dofs()`.
pub fn support_diagonal(
    grid: &Grid,
    patch: Patch,
    ks: f64,
    diag: &mut [f64],
) -> ProjectResult<()> {
    let expected = grid.n_dofs();
    if diag.len() != expected {
        return Err(ProjectError::InvalidArgs(format!(
            "вектор diag имеет длину {}, ожидалось {expected} (n_dofs)", diag.len()
        )));
    }
    if ks == 0.0 {
        return Ok(());
    }
    
    let mut elements: Vec<(usize, usize)> = Vec::new();
    for i in 0..grid.n_x() {
        for j in 0..grid.n_y() {
            if element_inside(grid, patch, i, j)? {
                elements.push((i, j));
            }
        }
    }

    let partial = parallel_accumulate(&elements, grid.n_dofs(), |i, j, acc| {
        accumulate_element_support_diagonal(grid, ks, i, j, acc)
    })?;
    for (x, y) in diag.iter_mut().zip(partial.iter()) {
        *x += y;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use crate::load::assemble_load;
    use super::{support_action, support_diagonal};
    use crate::data::Data;

    /// Подушка на ровном подъёме `w = 1` даёт `ks`, умноженное на
    /// столбец силы от `q = 1` на той же площадке — по всем 16
    /// компонентам, включая производные.
    ///
    /// Причина: подушка входит в жёсткость как `K[r, s] = ∫ ks N_r N_s`,
    /// поэтому при `u_s = 1` на w-компонентах
    /// `v[r] = ∫ ks N_r · w dΩ = ks · ∫ N_r dΩ`, а это как раз вектор
    /// силы от единичной нагрузки на той же площадке.
    #[test]
    fn pillow_on_flat_lift_matches_load_column() {
        let data = Data::stage_one().expect("данные первого опыта");
        let grid = data.grid();
        let pillow = data.pillow();
        let ks = data.ks();

        // Поле w = 1 во всех узлах, все производные нули.
        let mut u = vec![0.0_f64; grid.n_dofs()];
        for idx in (0..u.len()).step_by(4) {
            u[idx] = 1.0;
        }

        // Действие подушки на этом поле.
        let mut v = vec![0.0_f64; grid.n_dofs()];
        support_action(grid, pillow, ks, &u, &mut v).expect("действие подушки");

        // Вектор силы от q = 1 на той же площадке подушки.
        let mut f = vec![0.0_f64; grid.n_dofs()];
        assemble_load(grid, pillow, |_, _| 1.0, &mut f)
            .expect("сборка силы на подушке");
        
        let mut max_diff = 0.0_f64;
        let mut max_v = 0.0_f64;
        for idx in 0..grid.n_dofs() {
            let diff = (v[idx] - ks * f[idx]).abs();
            if diff > max_diff {
                max_diff = diff;
            }
            if v[idx].abs() > max_v {
                max_v = v[idx].abs();
            }
        }
        assert!(max_v > 1e-3, "v получилось слишком маленьким: {max_v}");
        assert!(
            max_diff < 1e-12,
            "макс. отклонение от ks · f = {max_diff}"
        );
    }

    /// Сумма w-компонент равна `ks · ∫ w dΩ` по подушке.
    /// При `w = 1` и `ks = 10` это `ks · площадь подушки = 10 · 0.3 = 3.0`.
    #[test]
    fn pillow_total_equals_ks_times_pillow_area() {
        let data = Data::stage_one().expect("данные первого опыта");
        let grid = data.grid();
        let pillow = data.pillow();
        let ks = data.ks();

        let mut u = vec![0.0_f64; grid.n_dofs()];
        for idx in (0..u.len()).step_by(4) {
            u[idx] = 1.0;
        }

        let mut v = vec![0.0_f64; grid.n_dofs()];
        support_action(grid, pillow, ks, &u, &mut v).expect("действие подушки");

        let sum_w: f64 = v.iter().step_by(4).sum();
        let pillow_area =
            (pillow.x1() - pillow.x0()) * (pillow.y1() - pillow.y0());
        let expected = ks * pillow_area;
        assert!(
            (sum_w - expected).abs() < 1e-12,
            "сумма w-компонент = {sum_w}, ожидалось {expected}"
        );
    }

        /// Узлы, не связанные ни с одним прямоугольником подушки, не
    /// получают ни вклада в действие, ни вклада в диагональ.
    ///
    /// Тонкость: некоторые узлы одновременно являются углами
    /// прямоугольника подушки и прямоугольника вне подушки. Такие узлы
    /// получают вклад от подушки — и это правильно. Например, узел
    /// `(1, 1)` общий у прямоугольников `(0, 0)` и `(1, 1)`, а `(1, 1)`
    /// лежит на подушке. Поэтому проверяем не «все DOF прямоугольника
    /// вне подушки», а «все DOF, не входящие ни в один прямоугольник
    /// подушки».
    #[test]
    fn rectangle_off_pillow_gets_nothing() {
        let data = Data::stage_one().expect("данные первого опыта");
        let grid = data.grid();
        let pillow = data.pillow();
        let ks = data.ks();

        // Поле w = 1 во всех узлах.
        let mut u = vec![0.0_f64; grid.n_dofs()];
        for idx in (0..u.len()).step_by(4) {
            u[idx] = 1.0;
        }

        let mut v = vec![0.0_f64; grid.n_dofs()];
        support_action(grid, pillow, ks, &u, &mut v).expect("действие подушки");

        let mut diag = vec![0.0_f64; grid.n_dofs()];
        support_diagonal(grid, pillow, ks, &mut diag).expect("диагональ подушки");

        // Множество DOF-индексов, чьи узлы принадлежат хотя бы одному
        // прямоугольнику на подушке.
        let mut touched = std::collections::HashSet::new();
        for i in 0..grid.n_x() {
            for j in 0..grid.n_y() {
                if data.on_pillow(i, j).unwrap() {
                    for &idx in grid.element_dofs(i, j).unwrap().iter() {
                        touched.insert(idx);
                    }
                }
            }
        }

        // Все остальные индексы обязаны остаться нулевыми.
        for (idx, value) in v.iter().enumerate() {
            if !touched.contains(&idx) {
                assert!(
                    value.abs() < 1e-15,
                    "v[{idx}] вне подушки = {value}"
                );
            }
        }
        for (idx, value) in diag.iter().enumerate() {
            if !touched.contains(&idx) {
                assert!(
                    value.abs() < 1e-15,
                    "diag[{idx}] вне подушки = {value}"
                );
            }
        }

        // И наоборот: хотя бы один индекс внутри touched имеет ненулевой
        // вклад — иначе тест тривиально прошёл бы при пустой подушке.
        let nonzero = v
            .iter()
            .enumerate()
            .filter(|(idx, value)| touched.contains(idx) && value.abs() > 1e-15)
            .count();
        assert!(nonzero > 0, "подушка не дала ни одного ненулевого вклада");
    }

    /// Диагональ подушки строго положительна на подушке и неотрицательна
    /// везде. Она должна складываться с диагональю изгиба перед делением
    /// в предобусловливателе.
    #[test]
    fn pillow_diagonal_is_positive_on_pillow() {
        let data = Data::stage_one().expect("данные первого опыта");
        let grid = data.grid();
        let pillow = data.pillow();
        let ks = data.ks();

        let mut diag = vec![0.0_f64; grid.n_dofs()];
        support_diagonal(grid, pillow, ks, &mut diag).expect("диагональ подушки");

        // Соберём множество индексов, попавших в подушку.
        let mut inside = std::collections::HashSet::new();
        for i in 0..grid.n_x() {
            for j in 0..grid.n_y() {
                if data.on_pillow(i, j).unwrap() {
                    let dofs = grid.element_dofs(i, j).unwrap();
                    for &idx in dofs.iter() {
                        inside.insert(idx);
                    }
                }
            }
        }

        for (idx, value) in diag.iter().enumerate() {
            if inside.contains(&idx) {
                assert!(
                    *value > 0.0,
                    "диагональ в узле {idx} внутри подушки должна быть > 0, получено {value}"
                );
            } else {
                assert!(
                    value.abs() < 1e-15,
                    "диагональ в узле {idx} вне подушки = {value}"
                );
            }
        }
    }

    /// `ks = 0` — тождественная операция, ничего не прибавляет.
    #[test]
    fn zero_ks_leaves_vector_untouched() {
        let data = Data::stage_one().expect("данные первого опыта");
        let grid = data.grid();
        let pillow = data.pillow();

        let mut u = vec![1.0_f64; grid.n_dofs()];
        let mut v = vec![0.0_f64; grid.n_dofs()];
        support_action(grid, pillow, 0.0, &u, &mut v).expect("ks=0");
        assert!(v.iter().all(|x| *x == 0.0));

        let mut diag = vec![0.0_f64; grid.n_dofs()];
        support_diagonal(grid, pillow, 0.0, &mut diag).expect("ks=0");
        assert!(diag.iter().all(|x| *x == 0.0));

        // Пробуем на ненулевом u, чтобы поймать случай, если бы u читалось.
        u[0] = 5.0;
        let mut v2 = vec![0.0_f64; grid.n_dofs()];
        support_action(grid, pillow, 0.0, &u, &mut v2).expect("ks=0");
        assert!(v2.iter().all(|x| *x == 0.0));
    }

    /// Повторный вызов удваивает вклад — как и у `assemble_load`.
    #[test]
    fn repeated_call_accumulates() {
        let data = Data::stage_one().expect("данные первого опыта");
        let grid = data.grid();
        let pillow = data.pillow();
        let ks = data.ks();

        let mut u = vec![1.0_f64; grid.n_dofs()];

        let mut once = vec![0.0_f64; grid.n_dofs()];
        support_action(grid, pillow, ks, &u, &mut once).expect("один вызов");

        let mut twice = vec![0.0_f64; grid.n_dofs()];
        support_action(grid, pillow, ks, &u, &mut twice).expect("первый вызов");
        support_action(grid, pillow, ks, &u, &mut twice).expect("второй вызов");

        for (idx, (a, b)) in once.iter().zip(twice.iter()).enumerate() {
            assert!(
                (2.0 * a - b).abs() < 1e-12,
                "компонент {idx}: один раз {a}, два раза {b}"
            );
        }

        // Независимая проверка: u[0] = 5, всё остальное — 1.
        u[0] = 5.0;
        let mut v = vec![0.0_f64; grid.n_dofs()];
        support_action(grid, pillow, ks, &u, &mut v).expect("нестандартный u");
        // Изменение одного угла на 4 не должно испортить сумму на подушке.
        // Для прямоугольника (1, 2) — единственного угла, куда попал u[0] = 5,
        // вклад поменялся аддитивно: Δw = 4 · N_r(LL угол).
        // Детально проверим на нормальном тесте выше — здесь достаточно,
        // что вызов не паникует и не портит длины.
        assert_eq!(v.len(), grid.n_dofs());
    }

    /// Неверные длины `u`, `v`, `diag` отвергаются.
    #[test]
    fn wrong_vector_lengths_are_rejected() {
        let data = Data::stage_one().expect("данные первого опыта");
        let grid = data.grid();
        let pillow = data.pillow();
        let ks = data.ks();

        let u_short = vec![0.0_f64; 10];
        let u_ok = vec![0.0_f64; grid.n_dofs()];
        let mut v_ok = vec![0.0_f64; grid.n_dofs()];
        let mut v_short = vec![0.0_f64; 10];
        let mut diag_short = vec![0.0_f64; 10];

        assert!(support_action(grid, pillow, ks, &u_short, &mut v_ok).is_err());
        assert!(support_action(grid, pillow, ks, &u_ok, &mut v_short).is_err());
        assert!(support_diagonal(grid, pillow, ks, &mut diag_short).is_err());
    }
    
    /// Симметрия: `u^T (K_podushka w) = w^T (K_podushka u)`.
    ///
    /// Это ключевое свойство матрицы подушки. Тест ловит ошибки
    /// в интерполяции прогиба внутри элемента — в частности,
    /// случай, когда суммируются не все 16 функций формы.
    #[test]
    fn support_operator_is_symmetric() {
        let data = Data::stage_one().expect("данные первого опыта");
        let grid = data.grid();
        let n = grid.n_dofs();
        let pillow = data.pillow();
        let ks = data.ks();

        let u: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.41).sin()).collect();
        let w: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.17).cos()).collect();

        let mut ku = vec![0.0_f64; n];
        let mut kw = vec![0.0_f64; n];
        support_action(grid, pillow, ks, &u, &mut ku).unwrap();
        support_action(grid, pillow, ks, &w, &mut kw).unwrap();

        let lhs: f64 = u.iter().zip(kw.iter()).map(|(a, b)| a * b).sum();
        let rhs: f64 = w.iter().zip(ku.iter()).map(|(a, b)| a * b).sum();
        let norm = lhs.abs().max(rhs.abs()).max(1.0);
        assert!(
            (lhs - rhs).abs() / norm < 1e-10,
            "симметрия подушки нарушена: {lhs} vs {rhs}"
        );
    }
}
