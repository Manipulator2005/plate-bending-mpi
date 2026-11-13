//! Один поток и несколько потоков на одних данных: поле, моменты и невязка.
//! Относительный допуск поля и моментов равен 1e-7.

use plate_bending::data::Data;
use plate_bending::solver::{Solution, solve};

const TOLERANCE: f64 = 1e-7;

/// Наибольшая разность, делённая на `max(1, наибольший модуль)`.
fn relative_difference<'a>(
    left: impl Iterator<Item = &'a f64> + Clone,
    right: impl Iterator<Item = &'a f64> + Clone,
) -> f64 {
    let scale = left
        .clone()
        .chain(right.clone())
        .fold(1.0_f64, |m, v| m.max(v.abs()));
    left.zip(right)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max)
        / scale
}

fn assert_same(one: &Solution, many: &Solution) {
    let field = relative_difference(one.displacement.iter(), many.displacement.iter());
    assert!(field < TOLERANCE, "field differs by {field}");

    let moments = relative_difference(one.moments.iter().flatten(), many.moments.iter().flatten());
    assert!(moments < TOLERANCE, "moments differ by {moments}");

    let reactions = relative_difference(one.reactions.iter(), many.reactions.iter());
    assert!(reactions < TOLERANCE, "reactions differ by {reactions}");

    assert!(one.residual < 1e-8, "one thread: residual {}", one.residual);
    assert!(
        many.residual < 1e-8,
        "several threads: residual {}",
        many.residual
    );
    assert!((one.residual - many.residual).abs() < 1e-8);
}

#[test]
fn stage_one_example_is_the_same_on_one_and_several_threads() {
    let data = Data::stage_one().unwrap();
    let one = solve(&data, 1).unwrap();
    for threads in [2, 3, 8] {
        let many = solve(&data, threads).unwrap();
        assert_same(&one, &many);
    }
}
