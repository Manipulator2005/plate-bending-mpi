//! Диагонали `K` и `C_b` на своих узлах ранга и обратная диагональ для PCG.

use super::action::{Bending, LocalMultiply, check_bending_material};
use super::distribution::Distribution;
use crate::BfsAndGeometry::bending::bending_element_diagonal;
use crate::BfsAndGeometry::viscous::viscous_element_diagonal;
use crate::errors::{ProjectError, ProjectResult};

impl Distribution {
    /// distributed_bending_diagonal(multiply, bending) -> Result<(), ProjectError>
    ///
    /// Прибавляет диагональ `K` к своим ячейкам `v`. Диагонали прямоугольников
    /// собираются так же, как силы в `distributed_bending`, вместе с возвратом
    /// вкладов фиктивных узлов владельцу. Значения `u` не читаются.
    /// Сборка учитывается в `workspace.timing` как одно умножение.
    pub fn distributed_bending_diagonal(
        &self,
        multiply: &mut LocalMultiply<'_>,
        bending: Bending,
    ) -> ProjectResult<()> {
        let element_diagonal = bending_element_diagonal(bending.flexural, bending.nu);
        self.distributed_action(
            multiply,
            check_bending_material(bending),
            |grid, i, j, _| element_diagonal(grid, i, j),
        )
    }

    /// distributed_viscous_diagonal(multiply, eta, bending) -> Result<(), ProjectError>
    ///
    /// Прибавляет диагональ `C_b` к своим ячейкам `v`. Те же шаги,
    /// что у `distributed_bending_diagonal`.
    pub fn distributed_viscous_diagonal(
        &self,
        multiply: &mut LocalMultiply<'_>,
        eta: &(impl Fn(f64, f64) -> f64 + Sync),
        bending: Bending,
    ) -> ProjectResult<()> {
        let element_diagonal = viscous_element_diagonal(eta, bending.flexural, bending.nu);
        self.distributed_action(
            multiply,
            check_bending_material(bending),
            |grid, i, j, _| element_diagonal(grid, i, j),
        )
    }
}

/// Обратная диагональ: предобусловливатель Якоби. Собирается один раз,
/// применяется на каждой итерации PCG без обменов.
#[derive(Clone, Debug)]
pub struct InverseDiagonal {
    inverse: Vec<f64>,
}

impl InverseDiagonal {
    /// new(diagonal) -> Result<InverseDiagonal, ProjectError>
    ///
    /// Обращает уже сложенную диагональ, например `diag(M) + a diag(C_b) + b diag(K)`
    /// на своих узлах. Каждый элемент должен быть конечным и положительным.
    pub fn new(diagonal: &[f64]) -> ProjectResult<Self> {
        if let Some(index) = diagonal.iter().position(|d| !(d.is_finite() && *d > 0.0)) {
            return Err(ProjectError::Numerical(format!(
                "элемент диагонали {index} равен {}, обратить его нельзя",
                diagonal[index]
            )));
        }
        Ok(Self {
            inverse: diagonal.iter().map(|d| 1.0 / d).collect(),
        })
    }

    /// apply(r, z) -> Result<(), ProjectError>
    ///
    /// `z_i = r_i / d_i`. Подходит как `LinearAction` предобусловливателя в `pcg_solve`.
    pub fn apply(&self, r: &[f64], z: &mut [f64]) -> ProjectResult<()> {
        if r.len() != self.inverse.len() || z.len() != self.inverse.len() {
            return Err(ProjectError::DimensionMismatch(format!(
                "ожидались r и z длины {}, получены {} и {}",
                self.inverse.len(),
                r.len(),
                z.len()
            )));
        }
        for ((z, r), inverse) in z.iter_mut().zip(r).zip(&self.inverse) {
            *z = r * inverse;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inverse_divides_by_the_diagonal() {
        let inverse = InverseDiagonal::new(&[2.0, 4.0, 0.5]).unwrap();
        let mut z = [0.0; 3];
        inverse.apply(&[1.0, 2.0, 3.0], &mut z).unwrap();
        assert_eq!(z, [0.5, 0.5, 6.0]);
        assert!(matches!(
            inverse.apply(&[1.0; 2], &mut z),
            Err(ProjectError::DimensionMismatch(_))
        ));
        assert!(matches!(
            inverse.apply(&[1.0; 3], &mut [0.0; 4]),
            Err(ProjectError::DimensionMismatch(_))
        ));
    }

    #[test]
    fn zero_negative_and_nan_are_rejected() {
        for bad in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            assert!(matches!(
                InverseDiagonal::new(&[1.0, bad]),
                Err(ProjectError::Numerical(_))
            ));
        }
    }
}
