//! A function of a program file, lowered on its own: it reaches the
//! program's definitions and values, the libraries beside the file and
//! their macros, wherever the caller runs.
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::process::Command;

use xetal_gpu_lower::{lower_function_in, lower_function_regions, FsLibraries, Libraries, Source};
use xetal_gpu_xir::{check, interp, Array, Data, Op, Result, Scalar, Shape, Ty};
use xetal_macro::{Found, Pair};

fn here(file: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/program").join(file)
}

fn read(file: &str) -> String {
    std::fs::read_to_string(here(file)).unwrap()
}

fn vectors(names: &[&str]) -> Vec<(String, Ty)> {
    let ty = Ty {
        scalar: Scalar::F64,
        shape: Shape(vec![3]),
    };
    names.iter().map(|n| (n.to_string(), ty.clone())).collect()
}

/// `function` of a program whose libraries are beside it alone, applied to `args`.
fn run(text: &str, function: &str, args: &[(&str, [f64; 3])], regions: bool) -> Result<Vec<f64>> {
    let source = Source {
        file: &here("main.xtl"),
        text,
        libraries: &FsLibraries::new(Vec::new()),
    };
    let names: Vec<&str> = args.iter().map(|(n, _)| *n).collect();
    let lowered = lower_function_in(&source, function, &vectors(&names), regions)?;
    let inputs: Vec<&str> = lowered
        .program
        .values
        .iter()
        .filter(|v| matches!(v.op, Op::Input))
        .map(|v| v.name.as_str())
        .collect();
    assert_eq!(inputs, names, "one input a parameter, by its name, in order");
    let bound: HashMap<String, Array> = args
        .iter()
        .map(|(n, v)| (n.to_string(), Array::floats(Shape(vec![3]), v.to_vec())))
        .collect();
    match &interp::run(&check(lowered.program)?, &bound)?[0].data {
        Data::Float(v) => Ok(v.clone()),
        other => panic!("floats expected, got {other:?}"),
    }
}

const ARGS: [(&str, [f64; 3]); 3] = [("n", [0.0, 0.6, 0.8]), ("l", [0.0, 0.0, 1.0]), ("c", [0.9, 0.5, 0.1])];

#[test]
fn a_function_of_a_program_gives_the_evaluators_answer() {
    let xetal = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../bin/xetal");
    let out = Command::new(&xetal)
        .args(["run", "--ascii"])
        .arg(here("main.xtl"))
        .output()
        .expect("the pinned xetal (just xetal)");
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let out = String::from_utf8(out.stdout).unwrap();
    let expected: Vec<f64> = out.lines().last().unwrap().split_whitespace().map(|t| t.parse().unwrap()).collect();
    assert_eq!(expected.len(), 3);
    for regions in [false, true] {
        let got = run(&read("main.xtl"), "u:l_ambert", &ARGS, regions).unwrap();
        for (g, e) in got.iter().zip(&expected) {
            assert!((g - e).abs() < 1e-5, "{got:?}, the evaluator {expected:?}");
        }
    }
}

#[test]
fn a_lambda_can_use_the_programs_names() {
    let got = run(
        &read("main.xtl"),
        "{ x -> diffuse * h:c_lamp x }",
        &[("x", [-1.0, 0.5, 2.0])],
        false,
    )
    .unwrap();
    assert_eq!(got, [0.0, 0.85 * 0.5, 0.85]);
}

#[test]
fn a_value_outside_the_subset_is_refused_by_name_when_used() {
    let text = "bad := w_here 0 1 1\nfine := 2.0\nu:f_ine := { x -> fine * x }\nu:b_ad := { x -> x + bad }\n";
    let args = [("x", [1.0, 2.0, 3.0])];
    assert_eq!(run(text, "u:f_ine", &args, false).unwrap(), [2.0, 4.0, 6.0]);
    let e = run(text, "u:b_ad", &args, false).unwrap_err();
    assert!(e.0.starts_with("bad: "), "{}", e.0);
}

#[test]
fn an_imported_librarys_private_value_is_reached_from_any_directory() {
    // The older entry point: its imports are found in the directory given.
    let dir = here("main.xtl").parent().unwrap().to_path_buf();
    let lowered = lower_function_regions("{ x -> sh:h_alf x }", &vectors(&["x"]), &dir, "\"sh:\" u_se< \"Shade\"", false).unwrap();
    let bound = HashMap::from([("x".to_string(), Array::floats(Shape(vec![3]), vec![1.0, 2.0, 3.0]))]);
    let out = interp::run(&check(lowered.program).unwrap(), &bound).unwrap();
    assert_eq!(out[0].data, Data::Float(vec![0.5, 1.0, 1.5]));
}

/// Libraries held in memory, as a browser holds them.
struct Held;

impl Libraries for Held {
    fn find(&self, spec: &str, from: &str) -> Option<Found> {
        self.find_both(spec, from).0
    }

    fn find_both(&self, spec: &str, _from: &str) -> Pair {
        let held = |file: &str| {
            Some(Found {
                key: format!("held/{file}"),
                name: file.to_string(),
                text: read(file),
            })
        };
        match spec {
            "Held" => (held("Shade.xtl"), held("Shade.xtlm")),
            _ => (None, None),
        }
    }
}

#[test]
fn the_caller_can_supply_the_libraries() {
    let text = read("main.xtl").replace("\"Shade\"", "\"Held\"");
    let source = Source {
        file: Path::new("nowhere/main.xtl"),
        text: &text,
        libraries: &Held,
    };
    let params = vectors(&["n", "l", "c"]);
    lower_function_in(&source, "u:l_ambert", &params, true).unwrap();
    let missing = Source {
        libraries: &FsLibraries::new(Vec::new()),
        ..source
    };
    assert!(lower_function_in(&missing, "u:l_ambert", &params, true).is_err());
}
