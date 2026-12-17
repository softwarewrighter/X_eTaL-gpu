//! Many threads may use the backend at once: their calls take turns.
use std::collections::HashMap;
use std::process::Command;

use xetal_gpu_mojo::host;
use xetal_gpu_opencl::Schedule;
use xetal_gpu_xir::{check, text, Array, Data, Shape};

#[test]
fn threads_that_open_run_and_unload_do_not_crash_the_runtime() {
    if host::mojo_path().is_none() {
        eprintln!("skipped: Mojo thread tests (no toolchain)");
        return;
    }
    let out = Command::new(env!("CARGO_BIN_EXE_xetal-mojo-stress"))
        .args(["--processes", "4", "--rounds", "4"])
        .output()
        .unwrap();
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stdout));
}

#[test]
fn threads_that_build_the_same_new_program_each_load_it_whole() {
    if host::mojo_path().is_none() {
        eprintln!("skipped: Mojo build test (no toolchain)");
        return;
    }
    // A constant of this moment, so that the cache has no build of it.
    let k = std::time::UNIX_EPOCH.elapsed().unwrap().as_nanos() as i64 % 1_000_000_007;
    let source = format!("%x = input i64 [2]\n%k = const i64 [] {k}\n%y = map add %x %k\noutput %y\n");
    let checked = check(text::parse(&source).unwrap()).unwrap();
    let inputs = HashMap::from([("x".to_string(), Array::ints(Shape(vec![2]), vec![1, 2]))]);
    let (emitted, _) = xetal_gpu_mojo::emit(&checked, &Schedule::default(), "same_build").unwrap();
    std::thread::scope(|s| {
        for _ in 0..4 {
            s.spawn(|| {
                let (out, _, _, _) = host::execute(&checked, &Schedule::default(), "same_build", &inputs).unwrap();
                assert_eq!(out[0].data, Data::Int(vec![k + 1, k + 2]));
            });
        }
    });
    // Nothing partial is left, and the cache does not grow with every test run.
    let (lib, built) = host::build(&host::mojo_path().unwrap(), &emitted, "same_build").unwrap();
    assert!(built.is_zero());
    let dir = lib.parent().unwrap();
    assert_eq!(std::fs::read_dir(dir).unwrap().count(), 2, "the source and the library");
    std::fs::remove_dir_all(dir).unwrap();
}
