//! A long range is not written into the program item by item: the
//! device builds it from two short constants (VizForge's ask VG2).
use std::collections::HashMap;
use std::path::Path;
use xetal_gpu_xir::{check, interp, text, Array, Const, Data, Op, Scalar, Shape, Ty};

fn lower(function: &str) -> xetal_gpu_lower::Lowered {
    let x = Ty {
        scalar: Scalar::I64,
        shape: Shape::scalar(),
    };
    xetal_gpu_lower::lower_function(function, &[("x".into(), x)], Path::new("."), "").unwrap()
}

fn run(lowered: xetal_gpu_lower::Lowered, x: i64) -> Vec<Array> {
    let checked = check(lowered.program).unwrap();
    let inputs = HashMap::from([("x".into(), Array::ints(Shape::scalar(), vec![x]))]);
    interp::run(&checked, &inputs).unwrap()
}

/// The longest constant a program holds, in items.
fn longest_constant(lowered: &xetal_gpu_lower::Lowered) -> usize {
    let items = |op: &Op| match op {
        Op::Const(Const::Int(v)) => v.len(),
        Op::Const(Const::Float(v)) => v.len(),
        Op::Const(Const::Bool(v)) => v.len(),
        _ => 0,
    };
    lowered.program.values.iter().map(|v| items(&v.op)).max().unwrap_or(0)
}

#[test]
fn a_million_pixel_indices_are_not_a_million_numbers_of_text() {
    let lowered = lower("{ x -> x + '+ r_/ (r_ange 1000000) - 1 }");
    assert!(
        longest_constant(&lowered) <= 1000,
        "longest constant: {}",
        longest_constant(&lowered)
    );
    let printed = text::print(&lowered.program);
    assert!(printed.len() < 20_000, "the program's text is {} bytes", printed.len());
    assert_eq!(run(lowered, 7)[0].data, Data::Int(vec![499_999_500_000 + 7]));
}

#[test]
fn every_item_is_the_evaluators_whatever_the_length() {
    // Lengths that are and are not a product of the two short constants' lengths.
    for n in [4096_i64, 4097, 10_007, 65_536, 99_999] {
        let lowered = lower(&format!("{{ x -> x + r_ange {n} }}"));
        assert!(
            longest_constant(&lowered) < n as usize / 8,
            "{n}: a constant of {}",
            longest_constant(&lowered)
        );
        let output = run(lowered, 0);
        assert_eq!(output[0].shape, Shape(vec![n as usize]));
        assert_eq!(output[0].data, Data::Int((1..=n).collect()), "r_ange {n}");
    }
    let zero_based = run(lower("{ x -> x + o_ffsets 5000 }"), 0);
    assert_eq!(zero_based[0].data, Data::Int((0..5000).collect()));
}

#[test]
fn a_short_range_stays_a_constant() {
    let lowered = lower("{ x -> x + r_ange 100 }");
    assert_eq!(longest_constant(&lowered), 100);
    assert_eq!(run(lowered, 1)[0].data, Data::Int((2..=101).collect()));
}

#[test]
fn a_long_constant_that_is_not_a_range_is_written_out() {
    // Counting down is data like any other: only a run of consecutive Ints is rebuilt.
    let lowered = lower("{ x -> x + 5001 - r_ange 5000 }");
    assert_eq!(run(lowered, 0)[0].data, Data::Int((1..=5000).rev().collect()));
}
