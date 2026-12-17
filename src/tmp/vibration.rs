//! Энергия и вязкость, пока ветки участников не слиты.
//!
//! Цикл по времени и отчёт лежат в [`crate::solver`]. После чтения
//! контрольной точки работа и потери нового отрезка снова нули — это делает цикл.

use crate::data::Data;
use crate::errors::{ProjectError, ProjectResult};
use crate::tmp::newmark::{self, PlateStrip};

pub(crate) fn with_viscosity(data: &Data) -> ProjectResult<Data> {
    let parameters = data.parameters();
    let grid = data.grid().clone();
    let lx = grid.lx();
    Data::new(grid, parameters, move |x, _| 0.02 * (1.0 + x / lx))
}

impl PlateStrip<'_, '_> {
    /// Механическая энергия `(v'Mv + d'Kd) / 2`; `scratch` — буфер длины куска ранга.
    pub(crate) fn energy(
        &mut self,
        velocity: &[f64],
        deflection: &[f64],
        scratch: &mut [f64],
    ) -> ProjectResult<f64> {
        self.apply(newmark::mass(), velocity, scratch)?;
        let kinetic = self.dot(velocity, scratch);
        self.apply(newmark::stiffness(), deflection, scratch)?;
        let potential = self.dot(deflection, scratch);
        let value = newmark::energy(kinetic, potential);
        if value.is_finite() {
            Ok(value)
        } else {
            Err(ProjectError::Numerical("энергия шага не конечна".into()))
        }
    }
}
