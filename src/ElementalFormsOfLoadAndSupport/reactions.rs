//! Реакции опор и баланс поперечных сил.
//!
//! Реакция — это невязка полной системы `r = K·d − f`,
//! вычисленная до исключения закреплённых строк. На свободных номерах
//! она близка к нулю (остаток решателя), на закреплённых — усилие
//! опоры. Компоненты при `w` — поперечные силы; компоненты при
//! производных — сопряжённые им обобщённые усилия. Смешивать их
//! в одну «силу» нельзя.
//!
//! Модуль предоставляет:
//! - [`reactions`] — полный вектор `r = K·d − f`;
//! - [`total_lateral_force`] — сумму всех w-компонент вектора;
//! - [`pillow_integral`] — численный интеграл `∫ k_s · w dΩ` по подушке;
//! - [`load_integral`] — интеграл нагрузки `∫ q dΩ` по площадке;
//! - [`balance_residual`] — разность левой и правой части баланса.
use crate::BfsAndGeometry::bfs::{N_GAUSS, GAUSS_POINTS, GAUSS_WEIGHTS, basis_at};
use crate::data::{element_inside, Patch};
use crate::errors::{ProjectError, ProjectResult};
use crate::grid::Grid;
use crate::ElementalFormsOfLoadAndSupport::operator::apply_k;

/// Посчитать полный вектор реакции `r = K · d − f`.
///
/// Все три вектора — длины `grid.n_dofs()`:
/// - `d_full` — полное перемещение (после раскладки короткого решения
///   обратно в полный вектор);
/// - `f_full` — полная правая часть, включая нагрузку и (если есть)
///   вклад краевого момента.
///
/// Возвращает `r` той же длины. На свободных номерах компоненты малы
/// (невязка решателя), на закреплённых — реакции опор.
pub fn reactions(
    grid: &Grid,
    d: f64,
    nu: f64,
    ks: f64,
    pillow: Patch,
    d_full: &[f64],
    f_full: &[f64],
    nthreads: usize,
) -> ProjectResult<Vec<f64>> {
    let expected = grid.n_dofs();
    if d_full.len() != expected {
        return Err(ProjectError::InvalidArgs(format!(
            "вектор d_full имеет длину {}, ожидалось {expected}",
            d_full.len()
        )));
    }
    
    if f_full.len() != expected {
        return Err(ProjectError::InvalidArgs(format!(
            "вектор f_full имеет длину {}, ожидалось {expected}",
            f_full.len()
        )));
    }
    
    let mut kd = vec![0.0_f64; expected];
    apply_k(grid, d, nu, ks, pillow, d_full, &mut kd, nthreads)?;
    
    for i in 0..expected {
        kd[i] -= f_full[i];
    }
    Ok(kd)
}

/// Сумма компонент вектора, отвечающих прогибу `w` во всех узлах.
///
/// Компоненты `w` лежат на позициях `0, 4, 8, ...` в глобальном
/// векторе, потому что каждый узел хранит четвёрку
/// `(w, w_x, w_y, w_xy)`.
///
/// Функция не проверяет длину — вызывающий должен передать вектор
/// длины `4 * n_nodes`.
pub fn total_lateral_force(r_full: &[f64]) -> f64 {
    r_full.iter().step_by(4).sum()
}

/// Численно посчитать интеграл `∫_{P_s} k_s · w dΩ`.
///
/// `w(x, y)` интерполируется по найденным узловым значениям
/// (полный вектор `d_full`). Интеграл берётся той же квадратурой
/// Гаусса, что и при сборке подушки, поэтому результат согласован
/// с матрицей подушки.
///
/// Возвращает ошибку, если `d_full.len() != grid.n_dofs()`.
pub fn pillow_integral(
    grid: &Grid,
    pillow: Patch,
    ks: f64,
    d_full: &[f64],
) -> ProjectResult<f64> {
    if d_full.len() != grid.n_dofs() {
        return Err(ProjectError::InvalidArgs(format!(
            "вектор d_full имеет длину {}, ожидалось {}",
            d_full.len(),
            grid.n_dofs()
        )));
    }
    
    if ks == 0.0 {
        return Ok(0.0)
    }
    
    let x_lines = grid.x_lines();
    let y_lines = grid.y_lines();
    let mut integral = 0.0_f64;
    
    for i in 0..grid.n_x() {
        for j in 0..grid.n_y() {
            if !element_inside(grid, pillow, i, j)? {
                continue;
            }
            let x0 = x_lines[i];
            let y0 = y_lines[j];
            let hx = x_lines[i + 1] - x0;
            let hy = y_lines[j + 1] - y0;
            let area = hx * hy;
            let dofs = grid.element_dofs(i, j)?;
            
            for a in 0..N_GAUSS {
                let xi = GAUSS_POINTS[a];
                for b in 0..N_GAUSS {
                    let eta = GAUSS_POINTS[b];
                    let basis = basis_at(xi, eta, hx, hy)?;
                    let mut w = 0.0_f64;
                    for s in 0..16 {
                        w += d_full[dofs[s]] * basis.n[s];
                    }
                    integral += GAUSS_WEIGHTS[a] * GAUSS_WEIGHTS[b] * area * ks * w;
                }
            }
        }
    }
    Ok(integral)
}

/// Интеграл распределённой нагрузки `∫_P q dΩ`.
///
/// Для площадки и постоянной `q` это просто `q · площадь`. Если
/// `q` — функция, то используется квадратура; интегрирование
/// совпадает с `assemble_load`, поэтому сумма w-компонент правой
/// части равна этому же числу.
pub fn load_integral<F>(grid: &Grid, load:Patch, q: F) -> ProjectResult<f64>
where
    F: Fn(f64, f64) -> f64,
{
    let x_lines = grid.x_lines();
    let y_lines = grid.y_lines();
    let mut integral = 0.0_f64;
    
    for i in 0..grid.n_x() {
        for j in 0..grid.n_y() {
            if !element_inside(grid, load, i, j)? {
                continue;
            }
            let x0 = x_lines[i];
            let y0 = y_lines[j];
            let hx = x_lines[i + 1] - x0;
            let hy = y_lines[j + 1] - y0;
            let area = hx * hy;
            
            for a in 0..N_GAUSS {
                let x = x0 + hx * GAUSS_POINTS[a];
                for b in 0..N_GAUSS {
                    let y = y0 + hy * GAUSS_POINTS[b];
                    integral += GAUSS_WEIGHTS[a] * GAUSS_WEIGHTS[b] * area * q(x, y);
                }
            }
        }
    }
    Ok(integral)
}

/// Разность левой и правой частей баланса поперечных сил.
///
/// Левая часть — сумма всех w-компонент реакции (не только
/// закреплённых). Правая — `∫ k_s · w dΩ − ∫ q dΩ`.
///
/// На точном решении `K·d − f = 0` на свободных номерах, поэтому
/// сумма w-компонент r оставшихся (закреплённых) номеров совпадает
/// с полной суммой. Формально функция возвращает левую минус правую
/// часть; на корректных данных результат близок к нулю.
///
/// При произвольном (не решении) векторе `d` равенство всё равно
/// выполняется: изгиб не даёт суммарной поперечной силы, а вклад
/// подушки и нагрузки уже учтён в правой части.
pub fn balance_residual<F> (
    grid: &Grid,
    d: f64,
    nu: f64,
    ks: f64,
    pillow: Patch,
    load: Patch,
    q: F,
    d_full: &[f64],
    f_full: &[f64],
    nthreads: usize,
) -> ProjectResult<f64>
where
    F: Fn(f64, f64) -> f64,
{
    let r = reactions(grid, d, nu, ks, pillow, d_full, f_full, nthreads)?;
    let lhs = total_lateral_force(&r);
    let right_pillow = pillow_integral(grid, pillow, ks, d_full)?;
    let right_load = load_integral(grid, load, q)?;
    Ok(lhs - (right_pillow - right_load))
}

#[cfg(test)]
mod tests {
    use super::{
        balance_residual, load_integral, pillow_integral, reactions,
        total_lateral_force,
    };
    use crate::ElementalFormsOfLoadAndSupport::bc::hinge_mask;
    use crate::data::Data;
    use crate::ElementalFormsOfLoadAndSupport::load::assemble_load;

    /// Вспомогательное: полный вектор правой части для первого опыта.
    fn stage_one_load(data: &Data) -> Vec<f64> {
        let q_value = data.q();
        let mut f = vec![0.0_f64; data.grid().n_dofs()];
        assemble_load(
            data.grid(),
            data.load(),
            move |_, _| q_value,
            &mut f,
        )
        .expect("сборка силы");
        f
    }

    /// Реакция на свободных номерах мала, если d — решение системы.
    ///
    /// На точном решении `K·d = f` на свободных, значит
    /// компоненты r на них почти нулевые. Возьмём точное решение
    /// для однородного случая: d = 0, f = 0 — тривиально; для
    /// неоднородного используем собственную сборку f и обнулим
    /// вектор d, тогда r = −f и на свободных номерах r равно −f.
    /// Проверим более полезную вещь: после подстановки «d, решающего
    /// систему», на свободных номерах r ≈ 0. Здесь мы синтезируем
    /// такое d подбором — для первого опыта d далеко не ноль,
    /// поэтому проверим иначе (см. следующий тест на баланс).
    #[test]
    fn reactions_shape_and_free_residual() {
        let data = Data::stage_one().expect("данные первого опыта");
        let grid = data.grid();
        let f = stage_one_load(&data);
        let mask = hinge_mask(grid);
        let d_zero = vec![0.0_f64; grid.n_dofs()];

        let r = reactions(
            grid,
            data.flexural(),
            data.nu(),
            data.ks(),
            data.pillow(),
            &d_zero,
            &f,
            1,
        )
        .expect("реакции");

        assert_eq!(r.len(), grid.n_dofs());
        // При d = 0 правая часть ровно f, значит r = −f.
        for (i, (&ri, &fi)) in r.iter().zip(f.iter()).enumerate() {
            assert!(
                (ri + fi).abs() < 1e-15,
                "r[{i}] = {ri}, ожидалось −f = {}",
                -fi
            );
        }
        // Заодно проверим, что маска согласована по длине.
        assert_eq!(mask.free.len() + mask.fixed.len(), grid.n_dofs());
    }

    /// Баланс поперечных сил при произвольном векторе d.
    ///
    /// Это ключевая проверка guide §23. Сумма всех w-компонент r
    /// равна `∫ k_s · w dΩ − ∫ q dΩ`. Изгиб в сумму не входит.
    /// Возьмём три разных вектора: нулевой, «плоский подъём»,
    /// произвольный детерминированный.
    #[test]
    fn lateral_balance_holds_for_arbitrary_vectors() {
        let data = Data::stage_one().expect("данные первого опыта");
        let grid = data.grid();
        let f = stage_one_load(&data);
        let n = grid.n_dofs();

        let q_value = data.q();
        let q_fn = move |_, _| q_value;

        // Вариант 1: d = 0. Тогда r = −f, сумма w-компонент = −∫ q dΩ.
        let d_zero = vec![0.0_f64; n];

        // Вариант 2: плоский подъём w = 1.
        let mut d_lift = vec![0.0_f64; n];
        for idx in (0..n).step_by(4) {
            d_lift[idx] = 1.0;
        }

        // Вариант 3: детерминированный ненулевой вектор.
        let d_rand: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.37).sin()).collect();

        for (label, d) in [("нулевой", &d_zero), ("подъём", &d_lift), ("случайный", &d_rand)] {
            let residual = balance_residual(
                grid,
                data.flexural(),
                data.nu(),
                data.ks(),
                data.pillow(),
                data.load(),
                q_fn,
                d,
                &f,
                1,
            )
            .expect("баланс");
            // Масштаб сравнения — модуль правой части или единица.
            let r = reactions(
                grid,
                data.flexural(),
                data.nu(),
                data.ks(),
                data.pillow(),
                d,
                &f,
                1,
            )
            .unwrap();
            let lhs = total_lateral_force(&r);
            let right_pillow = pillow_integral(grid, data.pillow(), data.ks(), d).unwrap();
            let right_load = load_integral(grid, data.load(), q_fn).unwrap();
            let rhs = right_pillow - right_load;
            let norm = lhs.abs().max(rhs.abs()).max(1.0);
            assert!(
                residual.abs() / norm < 1e-12,
                "{label}: LHS = {lhs}, RHS = {rhs}, разность = {residual}"
            );
        }
    }

    /// При нулевом d сумма w-компонент реакции равна −∫ q dΩ.
    ///
    /// Это частный случай баланса, но полезно как явный тест:
    /// подушка на нулевом поле даёт нулевой вклад, остаётся только
    /// интеграл нагрузки.
    #[test]
    fn zero_d_gives_minus_load_integral() {
        let data = Data::stage_one().expect("данные первого опыта");
        let grid = data.grid();
        let f = stage_one_load(&data);
        let d_zero = vec![0.0_f64; grid.n_dofs()];

        let r = reactions(
            grid,
            data.flexural(),
            data.nu(),
            data.ks(),
            data.pillow(),
            &d_zero,
            &f,
            1,
        )
        .unwrap();
        let lhs = total_lateral_force(&r);
        let q_value = data.q();
        let right_load =
            load_integral(grid, data.load(), move |_, _| q_value).unwrap();
        assert!(
            (lhs + right_load).abs() < 1e-12,
            "LHS = {lhs}, ожидалось −{right_load}"
        );
    }

    /// При плоском подъёме w = 1 сумма w-компонент реакции равна
    /// `ks · площадь подушки − ∫ q dΩ`. Изгиб не даёт вклада.
    #[test]
    fn flat_lift_gives_ks_area_minus_load() {
        let data = Data::stage_one().expect("данные первого опыта");
        let grid = data.grid();
        let f = stage_one_load(&data);
        let n = grid.n_dofs();

        let mut d_lift = vec![0.0_f64; n];
        for idx in (0..n).step_by(4) {
            d_lift[idx] = 1.0;
        }

        let r = reactions(
            grid,
            data.flexural(),
            data.nu(),
            data.ks(),
            data.pillow(),
            &d_lift,
            &f,
            1,
        )
        .unwrap();
        let lhs = total_lateral_force(&r);

        let pillow_area = (data.pillow().x1() - data.pillow().x0())
            * (data.pillow().y1() - data.pillow().y0());
        let q_value = data.q();
        let load_area = (data.load().x1() - data.load().x0())
            * (data.load().y1() - data.load().y0());
        let expected = data.ks() * pillow_area - q_value * load_area;

        assert!(
            (lhs - expected).abs() < 1e-12,
            "LHS = {lhs}, ожидалось {expected}"
        );
    }

    /// `total_lateral_force` суммирует именно w-компоненты, а не всё
    /// подряд. Проверим на векторе с известной суммой.
    #[test]
    fn total_lateral_force_picks_w_components() {
        let v = vec![1.0_f64, 10.0, 100.0, 1000.0, 2.0, 20.0, 200.0, 2000.0];
        // Сумма w-компонент: 1 + 2 = 3.
        assert!((total_lateral_force(&v) - 3.0).abs() < 1e-15);
    }

    /// `load_integral` на первом опыте равен площади площадки q · q.
    #[test]
    fn load_integral_matches_patch_area_times_q() {
        let data = Data::stage_one().expect("данные первого опыта");
        let grid = data.grid();
        let q_value = data.q();
        let integral =
            load_integral(grid, data.load(), move |_, _| q_value).unwrap();
        let area = (data.load().x1() - data.load().x0())
            * (data.load().y1() - data.load().y0());
        assert!((integral - area * q_value).abs() < 1e-14);
    }

    /// `pillow_integral` на плоском подъёме w = 1 равен `ks · площадь`.
    #[test]
    fn pillow_integral_matches_flat_lift() {
        let data = Data::stage_one().expect("данные первого опыта");
        let grid = data.grid();
        let n = grid.n_dofs();
        let mut d = vec![0.0_f64; n];
        for idx in (0..n).step_by(4) {
            d[idx] = 1.0;
        }
        let integral =
            pillow_integral(grid, data.pillow(), data.ks(), &d).unwrap();
        let area = (data.pillow().x1() - data.pillow().x0())
            * (data.pillow().y1() - data.pillow().y0());
        assert!((integral - data.ks() * area).abs() < 1e-12);
    }

    /// Неверная длина d_full или f_full отвергается.
    #[test]
    fn wrong_lengths_are_rejected() {
        let data = Data::stage_one().expect("данные первого опыта");
        let grid = data.grid();
        let d_ok = vec![0.0_f64; grid.n_dofs()];
        let d_bad = vec![0.0_f64; 10];
        let f_ok = vec![0.0_f64; grid.n_dofs()];

        assert!(reactions(
            grid,
            data.flexural(),
            data.nu(),
            data.ks(),
            data.pillow(),
            &d_bad,
            &f_ok,
            1,
        )
        .is_err());

        assert!(reactions(
            grid,
            data.flexural(),
            data.nu(),
            data.ks(),
            data.pillow(),
            &d_ok,
            &d_bad,
            1,
        )
        .is_err());
    }
}
