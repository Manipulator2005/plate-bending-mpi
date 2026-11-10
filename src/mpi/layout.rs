//! Адреса полей контрольной точки. Сам MPI здесь не вызывается.

/// Смещение в байтах компоненты `component` узла `node` в поле `field`.
///
/// Поля идут подряд: прогиб, скорость, ускорение (`field` равен 0, 1 или 2).
/// В каждом `n_nodes` узлов и четыре компоненты `f64`. Формула из описания:
/// `header + 8 * (4 * n_nodes * field + 4 * node + component)`.
pub fn component_offset(header: u64, n_nodes: u64, field: u64, node: u64, component: u64) -> u64 {
    header + 8 * (4 * n_nodes * field + 4 * node + component)
}

#[cfg(test)]
mod tests {
    use super::component_offset;

    #[test]
    fn offsets_follow_the_three_fields() {
        assert_eq!(component_offset(64, 2, 0, 0, 0), 64);
        assert_eq!(component_offset(64, 2, 0, 1, 3), 64 + 8 * 7);
        assert_eq!(component_offset(64, 2, 1, 1, 2), 64 + 8 * (8 + 4 + 2));
        assert_eq!(component_offset(64, 2, 2, 0, 0), 64 + 8 * 16);
    }
}
