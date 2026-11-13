//! Hinge boundary conditions and the split of degrees of freedom.
//!
//! A hinged edge keeps the plate from lifting off (`w = 0`) and allows
//! rotation about the edge tangent. The moment that would resist that
//! rotation is zero naturally, so no extra unknown is fixed.
//!
//! Component rule. Inside a node the order is `w, w_x, w_y, w_xy`:
//!
//! | Where the node is | Fixed | Left free |
//! |---|---|---|
//! | left or right edge | `w, w_y` | `w_x, w_xy` |
//! | bottom or top edge | `w, w_x` | `w_y, w_xy` |
//! | corner | `w, w_x, w_y` | `w_xy` |
//! | interior | — | all four |
//!
//! `w_xy` is never fixed, including at corners.
//!
//! The module provides:
//! - [`hinge_mask`] — the basic mask with a zero trace (every `d_c` is 0),
//!   used throughout stage one;
//! - [`hinge_mask_with_trace`] — a smooth nonzero trace on the boundary;
//! - [`BoundaryMask`] — the numbers and the index maps.

use crate::errors::{ProjectError, ProjectResult};
use crate::grid::Grid;

/// Place of a global number in the inverse map of the mask.
///
/// This replaces a pair of sentinels. The enum cannot confuse "absent"
/// with "present at position 0", and the compiler requires both cases.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Place {
    /// The number is not in the corresponding list.
    Absent,
    /// The number occupies position `usize` in the list.
    At(usize),
}

/// Split of degrees of freedom into fixed and free, plus the boundary values.
///
/// The index fields expand a short vector of free unknowns into the full
/// vector and back:
///
/// - `free[i]` — global number of the `i`-th free unknown;
/// - `fixed[i]` — global number of the `i`-th fixed unknown;
/// - `dc[i]` — prescribed value at `fixed[i]`;
/// - `free_index[g]` — position of global number `g` in `free`
///   (`Place::At(i)`) when it is free, otherwise `Place::Absent`;
/// - `fixed_index[g]` — position of global number `g` in `fixed`
///   (`Place::At(i)`) when it is fixed, otherwise `Place::Absent`.
///
/// Numbers start at zero. `free_index` and `fixed_index` both have length
/// `grid.n_dofs()`.
#[derive(Debug, Clone)]
pub struct BoundaryMask {
    /// Numbers of the free unknowns.
    pub free: Vec<usize>,
    /// Numbers of the fixed unknowns.
    pub fixed: Vec<usize>,
    /// Prescribed values on the fixed unknowns.
    /// In the basic case this is a zero vector. In the extended case
    /// it holds the smooth boundary trace.
    pub dc: Vec<f64>,
    /// Inverse map for the free numbers.
    free_index: Vec<Place>,
    /// Inverse map for the fixed numbers.
    fixed_index: Vec<Place>,
}

impl BoundaryMask {
    /// Whether global number `g` is free.
    ///
    /// Panics when `g >= grid.n_dofs()`. A silent `false` would hide an
    /// index mistake.
    pub fn is_free(&self, g: usize) -> bool {
        assert!(g < self.free_index.len(), "номер {g} вне диапазона");
        matches!(self.free_index[g], Place::At(_))
    }
    
    /// Whether global number `g` is fixed.
    pub fn is_fixed(&self, g: usize) -> bool {
        assert!(g < self.fixed_index.len(), "номер {g} вне диапазона");
        matches!(self.fixed_index[g], Place::At(_))
    }
    
    /// Position of number `g` in `free`, when it is there.
    pub fn free_position(&self, g: usize) -> Option<usize> {
        assert!(g < self.free_index.len(), "номер {g} вне диапазона");
        match self.free_index[g] {
            Place::At(i) => Some(i),
            Place::Absent => None,
        }
    }
    
    /// Position of number `g` in `fixed`, when it is there.
    pub fn fixed_position(&self, g: usize) -> Option<usize> {
        assert!(g < self.fixed_index.len(), "номер {g} вне диапазона");
        match self.fixed_index[g] {
            Place::At(i) => Some(i),
            Place::Absent => None,
        }
    }
    
    /// Expand a short vector of free unknowns into the full vector.
    ///
    /// Free numbers receive `x_short` in the order of `free`. Fixed numbers
    /// receive `dc`. The result has length `self.free_index.len()`.
    ///
    /// Returns an error when `x_short.len()` is not `self.free.len()`.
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
    
    /// Take the free components out of a full vector.
    ///
    /// The order matches `self.free`. The result has length `self.free.len()`.
    ///
    /// Returns an error when `y_full.len()` is not `self.free_index.len()`.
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
/// Hinge mask with a zero trace on the boundary.
///
/// # Arguments
/// - `grid`: Tensor grid whose boundary nodes are classified.
///
/// # Description
/// A vertical side fixes `w` and `w_y`. A horizontal side fixes `w` and
/// `w_x`. A corner fixes `w`, `w_x` and `w_y`. The twist `w_xy` stays
/// free everywhere. Every fixed value in this mask is zero. This is the
/// boundary used by the first-stage solve.
///
/// # Returns
/// - `BoundaryMask`: Global numbers of the free and fixed degrees of
///   freedom, and a zero trace on the fixed ones.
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

/// Build a hinge mask with a nonzero boundary trace.
///
/// `trace(x, y) -> [w, w_x, w_y, w_xy]` gives the physical values of all
/// four components at node `(x, y)`. Only the components that the hinge
/// actually fixes are taken from that tuple. An interior node keeps zeros
/// because `trace` is not called there.
///
/// The function does not check that neighbouring edges agree. The caller
/// owns that, usually by restricting one smooth polynomial to the contour.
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

/// Shared assembly of the mask.
///
/// `use_trace` chooses whether `dc` is filled from `trace`. The basic
/// call passes `false`, and `dc` stays zero.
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

    /// Utility: component index of a node for a global degree of freedom.
    /// 0 = w, 1 = w_x, 2 = w_y, 3 = w_xy.
    fn component(g: usize) -> usize {
        g % 4
    }

    /// Basic mask on the first grid: 64 free numbers and 36 fixed ones.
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

    /// No `w_xy` is fixed, neither on an edge nor at a corner.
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

    /// Every boundary `w` component is fixed.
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

    /// An interior node: all four degrees of freedom are free.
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

    /// A corner: `w`, `w_x` and `w_y` are fixed; `w_xy` is free.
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

    /// A left or right edge, away from corners: `w` and `w_y` are fixed; `w_x` and `w_xy` are free.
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

    /// A bottom or top edge, away from corners: `w` and `w_x` are fixed; `w_y` and `w_xy` are free.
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

    /// The inverse maps `free_index` and `fixed_index` agree with the
    /// arrays `free` and `fixed`.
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

    /// Expanding a short vector and restricting it back is the identity.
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

    /// Extended case: a nonzero smooth trace on the boundary.
    ///
    /// `trace` comes from `w = x² + y²`, so `w_x = 2x`, `w_y = 2y` and
    /// `w_xy = 0`. The test checks `dc` at four representative nodes.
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

    /// A trace with a NaN component is rejected.
    #[test]
    fn non_finite_trace_is_rejected() {
        let data = Data::stage_one().unwrap();
        let grid = data.grid();
        let result = hinge_mask_with_trace(grid, |x, _| [x, f64::NAN, 0.0, 0.0]);
        assert!(result.is_err());
    }
}
