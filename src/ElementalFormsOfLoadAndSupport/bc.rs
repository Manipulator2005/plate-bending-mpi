//! Граничные условия шарнира и разделение степеней свободы.
//!
//! Шарнирный край не даёт пластине оторваться (`w = 0`) и разрешает
//! поворот вокруг касательной к краю. Момент, который мешал бы этому
//! повороту, равен нулю сам по себе, поэтому лишнее неизвестное не закрепляется.
//!
//! Правило по компонентам. Внутри узла порядок `w, w_x, w_y, w_xy`:
//!
//! | Где узел | Закреплено | Свободно |
//! |---|---|---|
//! | левый или правый край | `w, w_y` | `w_x, w_xy` |
//! | нижний или верхний край | `w, w_x` | `w_y, w_xy` |
//! | угол | `w, w_x, w_y` | `w_xy` |
//! | внутри | — | все четыре |
//!
//! `w_xy` не закрепляется нигде, включая углы.
//!
//! Модуль даёт:
//! - [`hinge_mask`] — базовая маска с нулевым следом (каждый `d_c` равен 0),
//!   ей пользуется весь первый этап;
//! - [`hinge_mask_with_trace`] — гладкий ненулевой след на границе;
//! - [`BoundaryMask`] — номера и обратные отображения.

use crate::errors::{ProjectError, ProjectResult};
use crate::grid::Grid;

/// Место глобального номера в обратном отображении маски.
///
/// Это заменяет пару сентинелов. Перечисление не путает «нет в списке»
/// с «есть на позиции 0», и компилятор требует оба случая.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Place {
    /// Номера нет в соответствующем списке.
    Absent,
    /// Номер занимает позицию `usize` в списке.
    At(usize),
}

/// Разделение степеней свободы на закреплённые и свободные и значения на границе.
///
/// Поля индексов раскладывают короткий вектор свободных неизвестных в полный
/// и собирают его обратно:
///
/// - `free[i]` — глобальный номер `i`-го свободного неизвестного;
/// - `fixed[i]` — глобальный номер `i`-го закреплённого неизвестного;
/// - `dc[i]` — предписанное значение в `fixed[i]`;
/// - `free_index[g]` — позиция глобального номера `g` в `free`
///   (`Place::At(i)`), если он свободен, иначе `Place::Absent`;
/// - `fixed_index[g]` — позиция глобального номера `g` в `fixed`
///   (`Place::At(i)`), если он закреплён, иначе `Place::Absent`.
///
/// Номера начинаются с нуля. `free_index` и `fixed_index` имеют длину
/// `grid.n_dofs()`.
#[derive(Debug, Clone)]
pub struct BoundaryMask {
    /// Номера свободных неизвестных.
    pub free: Vec<usize>,
    /// Номера закреплённых неизвестных.
    pub fixed: Vec<usize>,
    /// Предписанные значения на закреплённых неизвестных.
    /// В базовом случае это нулевой вектор. В расширенном случае
    /// здесь лежит гладкий след на границе.
    pub dc: Vec<f64>,
    /// Обратное отображение свободных номеров.
    free_index: Vec<Place>,
    /// Обратное отображение закреплённых номеров.
    fixed_index: Vec<Place>,
}

impl BoundaryMask {
    /// Свободен ли глобальный номер `g`.
    ///
    /// Паникует при `g >= grid.n_dofs()`. Молчаливый `false` скрыл бы
    /// ошибку индекса.
    pub fn is_free(&self, g: usize) -> bool {
        assert!(g < self.free_index.len(), "номер {g} вне диапазона");
        matches!(self.free_index[g], Place::At(_))
    }
    
    /// Закреплён ли глобальный номер `g`.
    pub fn is_fixed(&self, g: usize) -> bool {
        assert!(g < self.fixed_index.len(), "номер {g} вне диапазона");
        matches!(self.fixed_index[g], Place::At(_))
    }
    
    /// Позиция номера `g` в `free`, если он там есть.
    pub fn free_position(&self, g: usize) -> Option<usize> {
        assert!(g < self.free_index.len(), "номер {g} вне диапазона");
        match self.free_index[g] {
            Place::At(i) => Some(i),
            Place::Absent => None,
        }
    }
    
    /// Позиция номера `g` в `fixed`, если он там есть.
    pub fn fixed_position(&self, g: usize) -> Option<usize> {
        assert!(g < self.fixed_index.len(), "номер {g} вне диапазона");
        match self.fixed_index[g] {
            Place::At(i) => Some(i),
            Place::Absent => None,
        }
    }
    
    /// Разложить короткий вектор свободных неизвестных в полный.
    ///
    /// Свободные номера получают `x_short` в порядке `free`. Закреплённые
    /// получают `dc`. Длина результата — `self.free_index.len()`.
    ///
    /// Ошибка возвращается, если `x_short.len()` не равно `self.free.len()`.
    pub fn expand(&self, x_short: &[f64]) -> ProjectResult<Vec<f64>> {
        if x_short.len() != self.free.len() {
            return Err(ProjectError::DimensionMismatch(format!(
                "длина короткого вектора {} не совпадает с числом свободных {}",
                x_short.len(),
                self.free.len(),
            )));
        }
        let mut full = vec![0.0_f64; self.free_index.len()];
        for (i, &g) in self.free.iter().enumerate() {
            full[g] = x_short[i];
        }
        for (i, &g) in self.fixed.iter().enumerate() {
            full[g] = self.dc[i];
        }
        Ok(full)
    }
    
    /// Взять из полного вектора свободные компоненты.
    ///
    /// Порядок совпадает с `self.free`. Длина результата — `self.free.len()`.
    ///
    /// Ошибка возвращается, если `y_full.len()` не равно `self.free_index.len()`.
    pub fn restrict(&self, y_full: &[f64]) -> ProjectResult<Vec<f64>> {
        if y_full.len() != self.free_index.len() {
            return Err(ProjectError::DimensionMismatch(format!(
                "длина полного вектора {} не совпадает с числом DOF {}",
                y_full.len(),
                self.free_index.len(),
            )));
        }
        Ok(self.free.iter().map(|&g| y_full[g]).collect())
    }
}

/// hinge_mask(grid) -> BoundaryMask
///
/// Маска шарнира с нулевым следом на границе.
///
/// # Arguments
/// - `grid`: тензорная сетка, чьи граничные узлы классифицируются.
///
/// # Description
/// Вертикальная сторона закрепляет `w` и `w_y`. Горизонтальная закрепляет
/// `w` и `w_x`. Угол закрепляет `w`, `w_x` и `w_y`. Кручение `w_xy` остаётся
/// свободным везде. Каждое закреплённое значение этой маски равно нулю.
/// Это граница решения первого этапа.
///
/// # Returns
/// - `BoundaryMask`: глобальные номера свободных и закреплённых степеней
///   свободы и нулевой след на закреплённых.
///
/// # Example
/// ```
/// use plate_bending::ElementalFormsOfLoadAndSupport::bc::hinge_mask;
/// use plate_bending::data::Data;
///
/// let data = Data::stage_one().unwrap();
/// let mask = hinge_mask(data.grid());
/// assert!(!mask.free.is_empty());
/// assert!(mask.dc.iter().all(|value| *value == 0.0));
/// ```
pub fn hinge_mask(grid: &Grid) -> BoundaryMask {
    build_mask(grid, |_, _| [0.0; 4], false)
}

/// Построить маску шарнира с ненулевым следом на границе.
///
/// `trace(x, y) -> [w, w_x, w_y, w_xy]` задаёт физические значения всех
/// четырёх компонент в узле `(x, y)`. Из четвёрки берутся только те
/// компоненты, которые шарнир действительно закрепляет. Внутренний узел
/// остаётся нулевым, потому что `trace` там не вызывается.
///
/// Функция не проверяет, что соседние стороны согласованы. Это дело
/// вызывающего: обычно один гладкий многочлен ограничивают на контур.
pub fn hinge_mask_with_trace<F>(grid: &Grid, trace: F) -> ProjectResult<BoundaryMask>
where
    F: Fn(f64, f64) -> [f64; 4],
{
    // Проверим, что значения следа конечны во всех граничных узлах.
    let x_lines = grid.x_lines();
    let y_lines = grid.y_lines();
    let nx = grid.n_x();
    let ny = grid.n_y();
    for i in 0..=nx {
        for j in 0..=ny {
            if i == 0 || i == nx || j == 0 || j == ny {
                let values = trace(x_lines[i], y_lines[j]);
                if !values.iter().all(|v| v.is_finite()) {
                    return Err(ProjectError::InvalidArgs(format!(
                        "trace не конечен в узле ({i}, {j}) = ({}, {})",
                        x_lines[i], y_lines[j]
                    )));
                }
            }
        }
    }
    Ok(build_mask(grid, trace, true))
}

/// Общая сборка маски.
///
/// `use_trace` выбирает, заполнять ли `dc` из `trace`. Базовый вызов
/// передаёт `false`, и `dc` остаётся нулевым.
fn build_mask<F>(grid: &Grid, trace: F, use_trace: bool) -> BoundaryMask
where
    F: Fn(f64, f64) -> [f64; 4],
{
    let n_dofs = grid.n_dofs();
    let nx = grid.n_x();
    let ny = grid.n_y();
    
    let mut free = Vec::<usize>::new();
    let mut fixed = Vec::<usize>::new();
    let mut dc = Vec::<f64>::new();
    let mut free_index = vec![Place::Absent; n_dofs];
    let mut fixed_index = vec![Place::Absent; n_dofs];
    
    for i in 0..=nx {
        for j in 0..=ny {
            let on_left = i == 0;
            let on_right = i == nx;
            let on_bottom = j == 0;
            let on_top = j == ny;
            
            // Внутренний узел: все четыре компоненты свободны.
            if !on_left && !on_right && !on_bottom && !on_top {
                for d in 0..4 {
                    let g = 4 * grid.node(i, j).expect("узел внутри сетки") + d;
                    free_index[g] = Place::At(free.len()); 
                    free.push(g);
                }
                continue;
            }
            
            // Компоненты 0=w, 1=w_x, 2=w_y, 3=w_xy.
            //
            // Закрепляем:
            //   w    — всегда, если узел на любом крае;
            //   w_x  — если узел на нижнем или верхнем крае;
            //   w_y  — если узел на левом или правом крае;
            //   w_xy — никогда.
            //
            // Иначе — свободна.
            let fix_w = true;
            let fix_wx = on_bottom || on_top;
            let fix_wy = on_left || on_right;
            
            let base = 4 * grid.node(i, j).expect("узел внутри сетки");
            let trace_values = if use_trace {
                trace(grid.x_lines()[i], grid.y_lines()[j])
            } else {
                [0.0; 4]
            };
            
            let components_fixed = [fix_w, fix_wx, fix_wy, false];
            for d in 0..4 {
                let g = base + d;
                if components_fixed[d] {
                    fixed_index[g] = Place::At(fixed.len());
                    fixed.push(g);
                    dc.push(trace_values[d]);
                } else {
                    free_index[g] = Place::At(free.len());
                    free.push(g);
                }
            }
        }
    }
    
    BoundaryMask {
        free,
        fixed,
        dc,
        free_index,
        fixed_index,
    }
}

#[cfg(test)]
mod tests {
    use super::{hinge_mask, hinge_mask_with_trace};
    use crate::data::Data;

    /// Утилита: номер компоненты узла для глобальной степени свободы.
    /// 0 = w, 1 = w_x, 2 = w_y, 3 = w_xy.
    fn component(g: usize) -> usize {
        g % 4
    }

    /// Базовая маска на первой сетке: 64 свободных номера и 36 закреплённых.
    #[test]
    fn stage_one_mask_counts_match_guide() {
        let data = Data::stage_one().unwrap();
        let grid = data.grid();
        let mask = hinge_mask(grid);

        assert_eq!(
            mask.free.len(),
            64,
            "свободных {}, ожидалось 64",
            mask.free.len()
        );
        assert_eq!(
            mask.fixed.len(),
            36,
            "закреплённых {}, ожидалось 36",
            mask.fixed.len()
        );
        assert_eq!(mask.free.len() + mask.fixed.len(), grid.n_dofs());
    }

    /// Ни один `w_xy` не закреплён: ни на крае, ни в углу.
    #[test]
    fn no_wxy_is_fixed() {
        let data = Data::stage_one().unwrap();
        let grid = data.grid();
        let mask = hinge_mask(grid);

        for &g in &mask.fixed {
            assert_ne!(
                component(g),
                3,
                "номер {g} соответствует w_xy, но попал в fixed"
            );
        }
    }

    /// Каждая граничная компонента `w` закреплена.
    #[test]
    fn all_boundary_w_are_fixed() {
        let data = Data::stage_one().unwrap();
        let grid = data.grid();
        let mask = hinge_mask(grid);

        let nx = grid.n_x();
        let ny = grid.n_y();
        for i in 0..=nx {
            for j in 0..=ny {
                if i == 0 || i == nx || j == 0 || j == ny {
                    let base = 4 * grid.node(i, j).unwrap();
                    // base — глобальный номер w в этом узле.
                    assert!(
                        mask.is_fixed(base),
                        "w в граничном узле ({i}, {j}) должно быть закреплено"
                    );
                }
            }
        }
    }

    /// Внутренний узел: все четыре степени свободы свободны.
    #[test]
    fn interior_node_is_fully_free() {
        let data = Data::stage_one().unwrap();
        let grid = data.grid();
        let mask = hinge_mask(grid);

        // На первой сетке внутренние узлы: i = 1..=3, j = 1..=3.
        for i in 1..=3 {
            for j in 1..=3 {
                let base = 4 * grid.node(i, j).unwrap();
                for d in 0..4 {
                    assert!(
                        mask.is_free(base + d),
                        "внутренний узел ({i}, {j}), компонента {d} должна быть свободна"
                    );
                }
            }
        }
    }

    /// Угол: закреплены `w`, `w_x` и `w_y`; `w_xy` свободна.
    #[test]
    fn corner_fixes_w_wx_wy_only() {
        let data = Data::stage_one().unwrap();
        let grid = data.grid();
        let mask = hinge_mask(grid);

        let corners = [(0, 0), (4, 0), (4, 4), (0, 4)];
        for (i, j) in corners {
            let base = 4 * grid.node(i, j).unwrap();
            assert!(mask.is_fixed(base), "угол ({i}, {j}): w должно быть закреплено");
            assert!(
                mask.is_fixed(base + 1),
                "угол ({i}, {j}): w_x должно быть закреплено"
            );
            assert!(
                mask.is_fixed(base + 2),
                "угол ({i}, {j}): w_y должно быть закреплено"
            );
            assert!(
                mask.is_free(base + 3),
                "угол ({i}, {j}): w_xy должно быть свободно"
            );
        }
    }

    /// Левый или правый край без углов: закреплены `w` и `w_y`; свободны `w_x` и `w_xy`.
    #[test]
    fn vertical_edges_fix_w_and_wy() {
        let data = Data::stage_one().unwrap();
        let grid = data.grid();
        let mask = hinge_mask(grid);

        // Левый край i = 0, j = 1..=3; правый край i = 4, j = 1..=3.
        for &i in &[0_usize, 4] {
            for j in 1..=3 {
                let base = 4 * grid.node(i, j).unwrap();
                assert!(mask.is_fixed(base), "край i={i}, j={j}: w");
                assert!(mask.is_free(base + 1), "край i={i}, j={j}: w_x");
                assert!(mask.is_fixed(base + 2), "край i={i}, j={j}: w_y");
                assert!(mask.is_free(base + 3), "край i={i}, j={j}: w_xy");
            }
        }
    }

    /// Нижний или верхний край без углов: закреплены `w` и `w_x`; свободны `w_y` и `w_xy`.
    #[test]
    fn horizontal_edges_fix_w_and_wx() {
        let data = Data::stage_one().unwrap();
        let grid = data.grid();
        let mask = hinge_mask(grid);

        // Нижний край j = 0, i = 1..=3; верхний край j = 4, i = 1..=3.
        for &j in &[0_usize, 4] {
            for i in 1..=3 {
                let base = 4 * grid.node(i, j).unwrap();
                assert!(mask.is_fixed(base), "край i={i}, j={j}: w");
                assert!(mask.is_fixed(base + 1), "край i={i}, j={j}: w_x");
                assert!(mask.is_free(base + 2), "край i={i}, j={j}: w_y");
                assert!(mask.is_free(base + 3), "край i={i}, j={j}: w_xy");
            }
        }
    }

    /// Обратные отображения `free_index` и `fixed_index` согласованы
    /// с массивами `free` и `fixed`.
    #[test]
    fn index_maps_are_consistent() {
        let data = Data::stage_one().unwrap();
        let grid = data.grid();
        let mask = hinge_mask(grid);

        for (i, &g) in mask.free.iter().enumerate() {
            assert_eq!(mask.free_position(g), Some(i));
        }
        for (i, &g) in mask.fixed.iter().enumerate() {
            assert_eq!(mask.fixed_position(g), Some(i));
            assert_eq!(mask.dc[i], 0.0, "в базовой маске dc должно быть нулём");
        }
    }

    /// Разложение короткого вектора и обратное сужение дают тождество.
    #[test]
    fn expand_then_restrict_is_identity() {
        let data = Data::stage_one().unwrap();
        let grid = data.grid();
        let mask = hinge_mask(grid);

        let x_short: Vec<f64> = (0..mask.free.len())
            .map(|i| ((i as f64) * 0.37).sin())
            .collect();
        let full = mask.expand(&x_short).unwrap();
        assert_eq!(full.len(), grid.n_dofs());
        let back = mask.restrict(&full).unwrap();
        for (a, b) in x_short.iter().zip(back.iter()) {
            assert!((a - b).abs() < 1e-15, "несовпадение: {a} vs {b}");
        }
    }

    /// Расширенный случай: ненулевой гладкий след на границе.
    ///
    /// `trace` взят из `w = x² + y²`, поэтому `w_x = 2x`, `w_y = 2y` и
    /// `w_xy = 0`. Тест проверяет `dc` в четырёх характерных узлах.
    #[test]
    fn trace_puts_expected_values_on_boundary() {
        let data = Data::stage_one().unwrap();
        let grid = data.grid();
        let mask = hinge_mask_with_trace(grid, |x, y| [x * x + y * y, 2.0 * x, 2.0 * y, 0.0])
            .unwrap();

        // Угол (0, 0): w = 0, w_x = 0, w_y = 0, w_xy закреплена не будет.
        let base = 4 * grid.node(0, 0).unwrap();
        // w в (0,0) закреплено, dc = 0.
        let dc_idx = mask.fixed_position(base).unwrap();
        assert_eq!(mask.dc[dc_idx], 0.0);

        // Угол (4, 4) = (1, 1): w = 2, w_x = 2, w_y = 2.
        let base = 4 * grid.node(4, 4).unwrap();
        let dc_w  = mask.fixed_position(base).unwrap();
        let dc_wx = mask.fixed_position(base + 1).unwrap();
        let dc_wy = mask.fixed_position(base + 2).unwrap();
        assert!((mask.dc[dc_w] - 2.0).abs() < 1e-14);
        assert!((mask.dc[dc_wx] - 2.0).abs() < 1e-14);
        assert!((mask.dc[dc_wy] - 2.0).abs() < 1e-14);

        // Узел на нижнем крае, i = 2, j = 0: x = 0.5, y = 0.
        // w = 0.25, w_x = 1.
        let base = 4 * grid.node(2, 0).unwrap();
        let dc_w = mask.fixed_position(base).unwrap();
        let dc_wx = mask.fixed_position(base + 1).unwrap();
        assert!((mask.dc[dc_w] - 0.25).abs() < 1e-14);
        assert!((mask.dc[dc_wx] - 1.0).abs() < 1e-14);

        // Узел на левом крае, i = 0, j = 2: x = 0, y = 0.5.
        // w = 0.25, w_y = 1.
        let base = 4 * grid.node(0, 2).unwrap();
        let dc_w = mask.fixed_position(base).unwrap();
        let dc_wy = mask.fixed_position(base + 2).unwrap();
        assert!((mask.dc[dc_w] - 0.25).abs() < 1e-14);
        assert!((mask.dc[dc_wy] - 1.0).abs() < 1e-14);
    }

    /// След с компонентой NaN отвергается.
    #[test]
    fn non_finite_trace_is_rejected() {
        let data = Data::stage_one().unwrap();
        let grid = data.grid();
        let result = hinge_mask_with_trace(grid, |x, _| [x, f64::NAN, 0.0, 0.0]);
        assert!(result.is_err());
    }
}
