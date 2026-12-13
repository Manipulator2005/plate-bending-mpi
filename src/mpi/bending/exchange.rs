//! Обмен номерами и значениями фиктивных узлов с соседним рангом.

use super::super::Context;
use super::action::agree_result;
use super::distribution::{Distribution, NeighborDofs};
use crate::errors::{ProjectError, ProjectResult};
use mpi::request::WaitGuard;
use mpi::traits::*;

/// Места `neighbor.global` в локальном векторе. Каждое место обязано лежать в `allowed`.
pub(super) fn local_slots(
    neighbor: &NeighborDofs,
    local_of_global: &[Option<usize>],
    allowed: std::ops::Range<usize>,
) -> ProjectResult<Vec<usize>> {
    neighbor
        .global
        .iter()
        .map(|&global| {
            local_of_global
                .get(global)
                .copied()
                .flatten()
                .filter(|index| allowed.contains(index))
                .ok_or_else(|| {
                    ProjectError::OutOfBounds(format!(
                        "глобальный номер {global} не отображается \
                         в локальный диапазон {allowed:?}"
                    ))
                })
        })
        .collect()
}

/// Непрерывная копия выбранных мест. Стыковой столбец в локальном векторе не подряд.
fn gather(local: &[f64], slots: &[usize]) -> Vec<f64> {
    slots.iter().map(|&index| local[index]).collect()
}

fn accumulate(local: &mut [f64], slots: &[usize], values: &[f64]) {
    for (&index, &value) in slots.iter().zip(values) {
        local[index] += value;
    }
}

/// Приём выставляется раньше отправки. Оба `WaitGuard` живут до конца области,
/// поэтому ожидание начинается, когда оба запроса уже есть.
fn exchange_buffers<T: Equivalence>(
    ctx: &Context,
    recv_from: Option<i32>,
    send_to: Option<i32>,
    recv: &mut [T],
    send: &[T],
    tag: i32,
) {
    mpi::request::scope(|scope| {
        let receiving = recv_from.map(|rank| {
            WaitGuard::from(
                ctx.world
                    .process_at_rank(rank)
                    .immediate_receive_into_with_tag(scope, recv, tag),
            )
        });
        let sending = send_to.map(|rank| {
            WaitGuard::from(
                ctx.world
                    .process_at_rank(rank)
                    .immediate_send_with_tag(scope, send, tag),
            )
        });
        let _wait = (receiving, sending);
    });
}

impl Distribution {
    /// Фиктивные узлы лежат в хвосте локального вектора в порядке `from_left.global`,
    /// поэтому принимаются и отправляются хвостом без упаковки.
    pub(super) fn check_halo_tail(&self, local_of_global: &[Option<usize>]) -> ProjectResult<()> {
        let expected: &[usize] = self.from_left.as_ref().map_or(&[], |left| &left.global);
        let owned_len = self.owned.len();
        let in_tail = self.halo.iter().enumerate().all(|(offset, &global)| {
            local_of_global.get(global).copied().flatten() == Some(owned_len + offset)
        });
        if self.halo == expected && in_tail {
            Ok(())
        } else {
            Err(ProjectError::OutOfBounds(
                "фиктивные узлы не лежат в хвосте в порядке списка левого соседа".into(),
            ))
        }
    }

    /// exchange_lists(ctx) -> Result<(), ProjectError>
    ///
    /// Каждый ранг отправляет левому соседу номера своих фиктивных узлов — то, что ему
    /// нужно, — сначала длину, затем список. Владелец сверяет принятый список
    /// со своим `to_right`: ошибка у любого ранга останавливает все. Метки `33` и `34`.
    pub fn exchange_lists(&self, ctx: &Context) -> ProjectResult<()> {
        const LENGTH_TAG: i32 = 33;
        const LIST_TAG: i32 = 34;

        ctx.assert_thread();
        let needed: Vec<u64> = self
            .from_left
            .as_ref()
            .map(|left| left.global.iter().map(|&global| global as u64).collect())
            .unwrap_or_default();
        let send_to = self.from_left.as_ref().map(|left| left.rank);
        let recv_from = self.to_right.as_ref().map(|right| right.rank);

        let mut length = [0_u64];
        let needed_length = [needed.len() as u64];
        exchange_buffers(
            ctx,
            recv_from,
            send_to,
            &mut length,
            &needed_length,
            LENGTH_TAG,
        );
        let mut requested = vec![0_u64; length[0] as usize];
        exchange_buffers(ctx, recv_from, send_to, &mut requested, &needed, LIST_TAG);

        let checked = match &self.to_right {
            Some(right)
                if right
                    .global
                    .iter()
                    .map(|&global| global as u64)
                    .ne(requested) =>
            {
                Err(ProjectError::InvalidArgs(format!(
                    "ранг {} просит не те номера, которые этот ранг собирается ему отправлять",
                    right.rank
                )))
            }
            _ => Ok(()),
        };
        agree_result(ctx, checked)
    }

    /// exchange_halo(ctx, local_of_global, local) -> Result<(), ProjectError>
    ///
    /// Отдаёт правому соседу значения стыка и пишет принятые фиктивные узлы в хвост `local`.
    /// Метка `31`. Вызов делает поток, создавший `Context`.
    pub fn exchange_halo(
        &self,
        ctx: &Context,
        local_of_global: &[Option<usize>],
        local: &mut [f64],
    ) -> ProjectResult<()> {
        const HALO_TAG: i32 = 31;

        ctx.assert_thread();

        let owned_len = self.owned.len();
        let expected = owned_len + self.halo.len();
        if local.len() != expected {
            return Err(ProjectError::DimensionMismatch(format!(
                "ожидалось {expected} локальных значений, получено {}",
                local.len()
            )));
        }

        if self.from_left.is_none() && self.to_right.is_none() {
            return Ok(());
        }
        self.check_halo_tail(local_of_global)?;

        let send_slots = match &self.to_right {
            Some(right) => local_slots(right, local_of_global, 0..owned_len)?,
            None => Vec::new(),
        };

        let send = gather(local, &send_slots);
        exchange_buffers(
            ctx,
            self.from_left.as_ref().map(|left| left.rank),
            self.to_right.as_ref().map(|right| right.rank),
            &mut local[owned_len..],
            &send,
            HALO_TAG,
        );
        Ok(())
    }

    /// return_halo(ctx, local_of_global, local) -> Result<(), ProjectError>
    ///
    /// Возвращает силы фиктивных узлов владельцу и прибавляет их к его ячейкам.
    /// Метка `32`. Свои силы при этом не затираются.
    pub fn return_halo(
        &self,
        ctx: &Context,
        local_of_global: &[Option<usize>],
        local: &mut [f64],
    ) -> ProjectResult<()> {
        const RETURN_TAG: i32 = 32;

        ctx.assert_thread();

        let owned_len = self.owned.len();
        let expected = owned_len + self.halo.len();
        if local.len() != expected {
            return Err(ProjectError::DimensionMismatch(format!(
                "ожидалось {expected} локальных значений, получено {}",
                local.len()
            )));
        }

        if self.from_left.is_none() && self.to_right.is_none() {
            return Ok(());
        }
        self.check_halo_tail(local_of_global)?;

        let recv_slots = match &self.to_right {
            Some(right) => local_slots(right, local_of_global, 0..owned_len)?,
            None => Vec::new(),
        };

        let mut recv = vec![0.0_f64; recv_slots.len()];
        exchange_buffers(
            ctx,
            self.to_right.as_ref().map(|right| right.rank),
            self.from_left.as_ref().map(|left| left.rank),
            &mut recv,
            &local[owned_len..],
            RETURN_TAG,
        );
        accumulate(local, &recv_slots, &recv);

        Ok(())
    }
}
