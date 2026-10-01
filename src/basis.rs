//! Заглушка базиса BFS-элемента.
//!
//! **Временный файл.** Когда Настенька передаст свою реализацию
//! `basis_at`, достаточно заменить этот модуль на его и не менять
//! остальной код.
//!
//! Углы обходятся против часовой стрелки от левого нижнего —
//! `(0,0), (1,0), (1,1), (0,1)`, и внутри каждого угла четыре функции 
//! идут в порядке `w, w_x, w_y, w_xy`.

/// Результат вычисления базиса в точке эталонного квадрата `[0,1]²`.
/// 
/// Поле `n` нужно для силы и подушки, поле `b` — внутри изгибной 
/// жёсткости.
#[derive(Debug, Clone, Copy)]
pub struct Basis {
    /// Значения функций формы: `n[r] = N_r(ξ, η)`.
    pub n: [f64; 16],
    /// Кривизны: `b[r] = (N_xx, N_yy, 2·N_xy)` в точке `(ξ, η)`.
    /// Двойка при смешанной производной сидит внутри — так удобнее
    /// собирать матрицу `Q` (guide §8, §10).
    pub b: [[f64; 3]; 16],
}

/// Значения и производные пары эрмитовых многочленов `(H, G)` в точке `t`.
///
/// Возвращает `(H0, H1, G0, G1)` вместе с первыми и вторыми производными:
/// `(h, h1, h2, g, g1, g2)`, где
/// - `h = [H0, H1]`, `g = [G0, G1]` — значения,
/// - `h1, g1` — первые производные,
/// - `h2, g2` — вторые производные.
///
/// Отрезок нормирован так, что `t = 0` — левый конец, `t = 1` — правый.
pub fn hermite(t: f64) -> (HermiteValues, HermiteValues, HermiteValues) {
    let t2 = t * t;
    let t3 = t2 * t;
    
    let h = [1.0 - 3.0 * t2 + 2.0 * t3, 3.0 * t2 - 2.0 * t3];
    let g = [t - 2.0 * t2 + t3, -t2 + t3];
    
    let h1 = [-6.0 * t + 6.0 * t2, 6.0 * t - 6.0 * t2];
    let g1 = [1.0 - 4.0 * t + 3.0 * t2, -2.0 * t + 3.0 * t2];

    let h2 = [-6.0 + 12.0 * t, 6.0 - 12.0 * t];
    let g2 = [-4.0 + 6.0 * t, -2.0 + 6.0 * t];
    
    (
        HermiteValues{ h, g },
        HermiteValues{ h: h1, g: g1 },
        HermiteValues{ h: h2, g: g2 },
    )
}

/// Упаковка четвёрки `H0, H1, G0, G1` (или соответствующих производных).
#[derive(Debug, Clone, Copy)]
pub struct HermiteValues {
    /// `[H0, H1]` — значения (или производные) эрмитовых функций «значение в конце».
    pub h: [f64; 2],
    /// `[G0, G1]` — значения (или производные) эрмитовых функций «наклон в конце».
    pub g: [f64; 2],
}

/// Значения 16 функций формы и их кривизн в точке `(ξ, η)` прямоугольника
/// с размерами `(hx, hy)`.
///
/// Порядок `r` полностью определён:
/// r = 4 * (номер угла) + сдвиг
/// угол: (0,0) -> 0, (1,0) -> 1, (1,1) -> 2, (0,1) -> 3
/// сдвиг: 0 = w, 1 = w_x, 2 = w_y, 3 = w_xy
/// Внутри `b[r]` компоненты `(N_xx, N_yy, 2 N_xy)` уже с двойкой.
pub fn basis_at(xi: f64, eta: f64, hx: f64, hy: f64) -> Basis {
    let (vxi, dxi, ddxi) = hermite(xi);
    let (veta, deta, ddeta) = hermite(eta);
    
    // Углы в порядке обхода: (a, b) = (0,0), (1,0), (1,1), (0,1).
    // Пара (a, b) — индексы H/G по ξ и η соответственно.
    let corners = [(0_usize, 0_usize), (1, 0), (1, 1), (0, 1)];
    
    let mut n = [0.0_f64; 16];
    let mut b = [[0.0_f64; 3]; 16];
    
    let hx2 = hx * hx;
    let hy2 = hy * hy;
    let hxhy = hx * hy;
    
    for (k, &(a, b_idx)) in corners.iter().enumerate() {
        // Функция прогиба: Ha(ξ) · Hb(η)
        let r = 4 * k;
        n[r] = vxi.h[a] * veta.h[b_idx];
        b[r] = [
            ddxi.h[a] * veta.h[b_idx] / hx2,
            vxi.h[a] * ddeta.h[b_idx] / hy2,
            2.0 * dxi.h[a] * deta.h[b_idx] / hxhy
        ];
        
        // Функция наклона по x: hx · Ga(ξ) · Hb(η)
        let r = 4 * k + 1;
        n[r] = hx * vxi.g[a] * veta.h[b_idx];
        b[r] = [
            dxi.h[a] * veta.h[b_idx] / hx,
            hx * vxi.g[a] * ddeta.h[b_idx] / hy2,
            dxi.g[a] * deta.h[b_idx] / hy,
        ];
        
        // Функция наклона по y: hy · Ha(ξ) · Gb(η)
        let r = 4 * k + 2;
        n[r] = hy * vxi.h[a] * veta.g[b_idx];
        b[r] = [
            hy * ddxi.h[a] * veta.g[b_idx] / hx2,
            vxi.h[a] * deta.g[b_idx] / hy,
            dxi.h[a] * deta.g[b_idx] / hx,
        ];
        
        // Функция крутки: hx · hy · Ga(ξ) · Gb(η)
        let r = 4 * k + 3;
        n[r] = hxhy * vxi.g[a] * veta.g[b_idx];
        b[r] = [
            hy * dxi.g[a] * veta.g[b_idx] / hx,
            hx * vxi.g[a] * ddeta.g[b_idx] / hy,
            dxi.g[a] * deta.g[b_idx],
        ];
    }
    
    Basis { n, b }
}

#[cfg(test)]
mod tests {
    use super::{basis_at, hermite};
    #[test]
    fn hermite_values_match_guide_table() {
        let (v0, d0, _) = hermite(0.0);
        let (v1, d1, _) = hermite(1.0);

        // В нуле: H0=1, H1=0, G0=0, G1=0.
        assert!((v0.h[0] - 1.0).abs() < 1e-15);
        assert!(v0.h[1].abs() < 1e-15);
        assert!(v0.g[0].abs() < 1e-15);
        assert!(v0.g[1].abs() < 1e-15);

        // В единице: H0=0, H1=1, G0=0, G1=0.
        assert!(v1.h[0].abs() < 1e-15);
        assert!((v1.h[1] - 1.0).abs() < 1e-15);
        assert!(v1.g[0].abs() < 1e-15);
        assert!(v1.g[1].abs() < 1e-15);

        // Производные: H0' = H1' = 0 в концах, G0'(0)=1, G1'(1)=1.
        assert!(d0.h[0].abs() < 1e-15);
        assert!(d0.h[1].abs() < 1e-15);
        assert!(d1.h[0].abs() < 1e-15);
        assert!(d1.h[1].abs() < 1e-15);
        assert!((d0.g[0] - 1.0).abs() < 1e-15);
        assert!(d0.g[1].abs() < 1e-15);
        assert!(d1.g[0].abs() < 1e-15);
        assert!((d1.g[1] - 1.0).abs() < 1e-15);
    }

    /// В каждом углу ровно одна функция прогиба равна 1, остальные — 0.
    /// Это проверяет интерполяционное свойство базиса.
    #[test]
    fn interpolation_property_at_corners() {
        let cases = [
            // (ξ, η, ожидаемый индекс w-функции)
            (0.0, 0.0, 0),
            (1.0, 0.0, 4),
            (1.0, 1.0, 8),
            (0.0, 1.0, 12),
        ];
        for (xi, eta, expected_w_index) in cases {
            let basis = basis_at(xi, eta, 1.0, 1.0);
            for r in (0..16).step_by(4) {
                let want = if r == expected_w_index { 1.0 } else { 0.0 };
                assert!(
                    (basis.n[r] - want).abs() < 1e-14,
                    "угол ({xi}, {eta}), r = {r}: получено {}, ожидалось {want}",
                    basis.n[r]
                );
            }
        }
    }
}
