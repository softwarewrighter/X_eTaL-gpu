//! Uses the Mojo runtime from several threads, in processes of its own,
//! and says how many crashed and what was running when they did: whether
//! the lock of `calls.rs` is enough, and (with fewer calls serialized)
//! which calls of a Mojo version race.

use std::collections::HashMap;
use std::process::{Command, ExitCode, Stdio};

use xetal_gpu_mojo::calls::{parse, unfinished, SERIALIZE, TRACE};
use xetal_gpu_mojo::host::{self, Library};
use xetal_gpu_opencl::Schedule;
use xetal_gpu_xir::{check, interp, text, Array, Checked, Shape};

const USAGE: &str = "\
usage: xetal-mojo-stress [OPTIONS]
  --processes N       processes to run, one after another (25)
  --threads N         threads in each (8)
  --rounds N          times each thread repeats its calls (10)
  --calls WHAT        what they repeat: init, info, run, all (reload the library, then every call) (all)
  --warm              open the device once before the threads start
  --shared            one library for every thread (each has its own otherwise)
  --serialize LIST    calls that take the lock: all, none, or some of load,init,info,run,unload (all)
  --trace             print the whole trace of the first process that fails
Before the threads start, the libraries are built, and for init, info and run loaded (and initialized).";

#[derive(Clone)]
struct Options {
    processes: usize,
    threads: usize,
    rounds: usize,
    calls: String,
    shared: bool,
    warm: bool,
    serialize: String,
    trace: bool,
    child: bool,
}

fn options(args: &[String]) -> Result<Options, String> {
    let mut o = Options {
        processes: 25,
        threads: 8,
        rounds: 10,
        calls: "all".into(),
        shared: false,
        warm: false,
        serialize: "all".into(),
        trace: false,
        child: false,
    };
    let mut args = args.iter();
    while let Some(a) = args.next() {
        let mut value = || args.next().cloned().ok_or(format!("{a} needs a value"));
        let count = |v: String| v.parse().ok().filter(|n| *n > 0).ok_or(format!("{a}: `{v}` is not a count"));
        match a.as_str() {
            "--processes" => o.processes = count(value()?)?,
            "--threads" => o.threads = count(value()?)?,
            "--rounds" => o.rounds = count(value()?)?,
            "--calls" => o.calls = value()?,
            "--serialize" => o.serialize = value()?,
            "--warm" => o.warm = true,
            "--shared" => o.shared = true,
            "--trace" => o.trace = true,
            "--child" => o.child = true,
            _ => return Err(format!("unknown option {a}")),
        }
    }
    if !["init", "info", "run", "all"].contains(&o.calls.as_str()) {
        return Err(format!("--calls: `{}` is not init, info, run or all", o.calls));
    }
    parse(&o.serialize)?;
    Ok(o)
}

/// The program of library `k`: a fused stage, a guard and a reduction.
fn program(k: usize) -> Checked {
    let source = format!(
        "%x = input i64 [1000]\n%k = const i64 [] {k}\n%y = map mul %x %k\n%s = reduce add %y\n%n = const i64 [] -1\n%bad = map eq %s %n\n%g = guard %bad {}\noutput %y\noutput %s\n",
        text::encode_message("unexpected sum")
    );
    check(text::parse(&source).expect("the stress program parses")).expect("and checks")
}

fn child(o: &Options) -> Result<(), String> {
    let fail = |e: xetal_gpu_mojo::Error| e.0;
    let mojo = host::mojo_path().ok_or("no Mojo compiler (just mojo installs it)")?;
    let inputs = HashMap::from([("x".to_string(), Array::ints(Shape(vec![1000]), (1..=1000).collect()))]);
    let reload = o.calls == "all";
    let mut made = Vec::new();
    for k in 0..if o.shared { 1 } else { o.threads } {
        let checked = program(k + 2);
        let name = format!("stress_{}", k + 2);
        let (source, abi) = xetal_gpu_mojo::emit(&checked, &Schedule::default(), &name).map_err(fail)?;
        let (path, _) = host::build(&mojo, &source, &name).map_err(fail)?;
        let expected = interp::run(&checked, &inputs).map_err(|e| e.0)?;
        let loaded = if reload {
            None
        } else {
            let library = Library::load(&path).map_err(fail)?;
            if o.calls != "init" {
                library.init().map_err(fail)?;
            }
            Some(library)
        };
        made.push((checked, abi, path, expected, loaded));
    }
    if o.warm {
        host::device_info().map_err(fail)?;
    }
    let work = |t: usize| -> Result<(), String> {
        let (checked, abi, path, expected, loaded) = &made[t % made.len()];
        for _ in 0..o.rounds {
            let own;
            let library = match loaded {
                Some(library) => library,
                None => {
                    own = Library::load(path).map_err(fail)?;
                    &own
                }
            };
            if reload || o.calls == "init" {
                library.init().map_err(fail)?;
            }
            if reload || o.calls == "info" {
                library.device_info().map_err(fail)?;
            }
            if reload || o.calls == "run" {
                let (got, _) = library.run(checked, abi, &inputs).map_err(fail)?;
                if got != *expected {
                    return Err(format!("library {t}: a wrong answer"));
                }
            }
        }
        Ok(())
    };
    std::thread::scope(|s| {
        let threads: Vec<_> = (0..o.threads).map(|t| s.spawn(move || work(t))).collect();
        threads.into_iter().try_for_each(|t| t.join().expect("a thread panicked"))
    })
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let o = match options(&args) {
        Ok(o) => o,
        Err(e) => {
            eprintln!("{e}\n{USAGE}");
            return ExitCode::from(2);
        }
    };
    if o.child {
        return match child(&o) {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("{e}");
                ExitCode::FAILURE
            }
        };
    }
    let exe = std::env::current_exe().expect("this program's path");
    let mut failed = 0;
    for p in 1..=o.processes {
        let out = Command::new(&exe)
            .args(&args)
            .arg("--child")
            .env(SERIALIZE, &o.serialize)
            .env(TRACE, "1")
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .output()
            .expect("this program runs itself");
        if out.status.success() {
            continue;
        }
        failed += 1;
        let stderr = String::from_utf8_lossy(&out.stderr);
        println!("process {p}: {}", out.status);
        for call in unfinished(&stderr) {
            println!("  running: {call}");
        }
        for line in stderr
            .lines()
            .filter(|l| !l.starts_with("mojo-trace ") && !l.trim().is_empty())
            .take(8)
        {
            println!("  said: {line}");
        }
        if o.trace && failed == 1 {
            print!("{stderr}");
        }
    }
    println!(
        "{failed} of {} processes failed: {} threads, {} rounds of {}, {}, serialized: {}",
        o.processes,
        o.threads,
        o.rounds,
        o.calls,
        match (o.shared, o.warm) {
            (true, true) => "one library, the device opened before",
            (true, false) => "one library",
            (false, true) => "a library each, the device opened before",
            (false, false) => "a library each",
        },
        o.serialize
    );
    ExitCode::from(u8::from(failed > 0))
}
