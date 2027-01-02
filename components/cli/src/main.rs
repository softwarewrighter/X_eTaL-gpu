//! `xetal-gpu`: the X_eTaL-gpu tool.
//!
//! ```text
//! xetal-gpu check FILE.xir                    parse and check; every value with its type
//! xetal-gpu devices                           the OpenCL devices found
//! xetal-gpu run FILE.xir [--device cpu|opencl:N] [--bind NAME=1,2,3 | NAME=@FILE]...
//!                                             run; each output printed as xetal prints it
//! xetal-gpu print FILE.xir                    the program in its canonical text form
//! xetal-gpu kernel FILE.xir [SCHEDULE]        the OpenCL C it would run
//! xetal-gpu explain FILE.xir [SCHEDULE]       the plan: buffers, kernels, launches
//!   SCHEDULE: --float f32|f64  --int i32|i64  --work-group N
//! ```

mod batches;

use std::collections::HashMap;
use std::process::ExitCode;

use xetal_gpu_lower::Printed;
use xetal_gpu_opencl::{explain, plan, Schedule, Width};
use xetal_gpu_runtime::{describe_bytes, devices, program_binary, readable_strings, Prepared};
use xetal_gpu_xir::{binary, check, format, run, text, Array, Checked, Data, Error, Op, Program, Result, Scalar, Shape, ValueId};

const USAGE: &str = "\
usage: xetal-gpu COMMAND FILE [OPTIONS]
  FILE is an .xir program, or an .xtl program lowered from X_eTaL source first
  (its libraries beside it and on XETAL_PATH; the twins' oracle is the evaluator)
  lower FILE.xtl                 the XIR program the X_eTaL source lowers to
  lower-function FILE --param NAME:TYPE[:DIMS]... [--uses IMPORTS | --function NAME] [--regions]
                                 one function: FILE holds its text, or is a program that defines NAME (u:n_ame)
  check FILE.xir                 parse and check: every value with its type
  devices                        OpenCL devices (opencl:N) and the default Mojo GPU
  run FILE.xir [--device cpu|opencl:N|mojo] [SCHEDULE]   run; each output printed as xetal prints it
      [--bind NAME=1,2,3 | --bind NAME=@FILE]...   items, text file or XTLARR01 binary array
      [--time]                       on a device, where the time went, to standard error
      [--repeat N] [--refresh NAME]...   reuse kernels/buffers; reupload named inputs each repeat
      [--advance NAME=STEP]... [--save-repeats DIR]   advance scalar Int inputs; save every CPU/OpenCL repeat
      [--ring N]                     keep outputs in N resident slots; each export overlaps the next repeat
  print FILE.xir                 the program in its canonical text form
  kernel FILE.xir [SCHEDULE]     the OpenCL C 1.2 source it would run (--backend mojo: the Mojo source)
  memory FILE.xir [SCHEDULE]     logical/physical allocation bytes, buffers, launches and guards
  explain FILE.xir [SCHEDULE]    the plan: buffers, kernels, launches, in words
  binary FILE.xir [--device opencl:N] [SCHEDULE] [--out FILE]   build the kernels on the device and report what
      its compiler keeps (CL_PROGRAM_BINARY_TYPE, CL_PROGRAM_BINARY_SIZES, what the bytes look like); --out writes them
    SCHEDULE: --float f32|f64 (f32)  --int i32|i64 (i64)  --work-group N (256)  --tile T (0)  --schedule FILE (a schedules/*.toml; the flags override it)
  pack f32|f64|i64 SHAPE INPUT.txt OUTPUT.xta   convert text items (shape: 2,3 or scalar)
  --regions                                  experimental OpenCL local loops/scalar each (also CPU IR)
  version";

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let regions = args.iter().any(|arg| arg == "--regions");
    let args: Vec<String> = args.into_iter().filter(|arg| arg != "--regions").collect();
    match dispatch(&args, regions) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("xetal-gpu: {e}");
            ExitCode::FAILURE
        }
    }
}

fn dispatch(args: &[String], regions: bool) -> Result<()> {
    let Some(cmd) = args.first() else { return Err(Error(USAGE.into())) };
    match cmd.as_str() {
        "pack" => pack(&args[1..]),
        "version" | "--version" | "-V" => {
            println!("xetal-gpu {}", env!("CARGO_PKG_VERSION"));
            Ok(())
        }
        "help" | "--help" | "-h" => {
            println!("{USAGE}");
            Ok(())
        }
        "check" => {
            let checked = load(args.get(1), regions)?.checked;
            for (i, v) in checked.program.values.iter().enumerate() {
                println!("%{} : {} = {}", v.name, checked.types[i], describe(&checked.program, &v.op));
            }
            for o in &checked.program.outputs {
                println!("output %{}", checked.program.value(*o).name);
            }
            Ok(())
        }
        "print" | "lower" => {
            let loaded = load(args.get(1), regions)?;
            print!("{}", text::print(&loaded.checked.program));
            for (what, reason) in &loaded.reasons {
                eprintln!("evaluated by xetal: {what}: {reason}");
            }
            Ok(())
        }
        "lower-function" => {
            let file = args.get(1).ok_or_else(|| Error("lower-function requires FILE".into()))?;
            let mut params = Vec::new();
            let mut uses = String::new();
            let mut function: Option<&String> = None;
            let mut i = 2;
            while i < args.len() {
                match args[i].as_str() {
                    "--regions" => {
                        i += 1;
                    }
                    "--uses" => {
                        uses = args
                            .get(i + 1)
                            .cloned()
                            .ok_or_else(|| Error("--uses requires library imports".into()))?;
                        i += 2;
                    }
                    "--function" => {
                        function = Some(args.get(i + 1).ok_or_else(|| Error("--function requires a name".into()))?);
                        i += 2;
                    }
                    "--param" => {
                        let value = args.get(i + 1).ok_or_else(|| Error("--param requires NAME:TYPE[:DIMS]".into()))?;
                        let parts: Vec<_> = value.split(':').collect();
                        if !(2..=3).contains(&parts.len()) {
                            return Err(Error("--param requires NAME:TYPE[:DIMS]".into()));
                        }
                        let scalar = match parts[1] {
                            "i64" => Scalar::I64,
                            "i32" => Scalar::I32,
                            "f64" => Scalar::F64,
                            "f32" => Scalar::F32,
                            "bool" => Scalar::Bool,
                            _ => return Err(Error("unknown parameter scalar type".into())),
                        };
                        let dims = if parts.len() == 2 {
                            Vec::new()
                        } else {
                            parts[2]
                                .split(',')
                                .map(|s| s.parse::<usize>().map_err(|_| Error("invalid parameter dimension".into())))
                                .collect::<Result<Vec<_>>>()?
                        };
                        params.push((
                            parts[0].to_string(),
                            xetal_gpu_xir::Ty {
                                scalar,
                                shape: Shape(dims),
                            },
                        ));
                        i += 2;
                    }
                    other => return Err(Error(format!("unknown lower-function option {other}"))),
                }
            }
            let path = std::path::Path::new(file);
            let source = std::fs::read_to_string(path).map_err(|e| Error(e.to_string()))?;
            let lowered = match function {
                Some(_) if !uses.is_empty() => {
                    return Err(Error(
                        "--uses is for a function's text: with --function, FILE's own imports are used".into(),
                    ));
                }
                Some(name) => {
                    let program = xetal_gpu_lower::Source {
                        file: path,
                        text: &source,
                        libraries: &xetal_gpu_lower::FsLibraries::from_env(),
                    };
                    xetal_gpu_lower::lower_function_in(&program, name, &params, regions)?
                }
                None => {
                    let dir = path.parent().unwrap_or_else(|| std::path::Path::new("."));
                    xetal_gpu_lower::lower_function_regions(&source, &params, dir, &uses, regions)?
                }
            };
            println!("{}", text::print(&lowered.program));
            Ok(())
        }
        "devices" => {
            let found = devices()?;
            if found.is_empty() {
                println!("no OpenCL device found (no OpenCL library, or no platform reports a device)");
            }
            for d in found {
                println!(
                    "opencl:{}  {} ({}, {}; {}), {} compute units, work-groups to {}, {} MB, {}",
                    d.index,
                    d.name,
                    d.kind,
                    d.vendor,
                    d.version,
                    d.compute_units,
                    d.max_work_group,
                    d.global_mem_bytes / (1024 * 1024),
                    if d.fp64 { "fp64" } else { "no fp64" }
                );
            }
            match xetal_gpu_mojo::host::device_info() {
                Ok(Some(info)) => println!("mojo  {info}"),
                Ok(None) => eprintln!("mojo unavailable: no compiler (just mojo installs it)"),
                Err(e) => return Err(Error(format!("mojo discovery: {e}"))),
            }
            Ok(())
        }
        "kernel" if args.iter().any(|a| a == "--backend") => {
            // --backend mojo: the Mojo source the Mojo backend would build.
            let loaded = load(args.get(1), regions)?;
            let k = args.iter().position(|a| a == "--backend").unwrap();
            let backend = args.get(k + 1).cloned().unwrap_or_default();
            if backend != "mojo" {
                return Err(Error(format!(
                    "--backend takes `mojo` (the OpenCL source needs no flag), got `{backend}`"
                )));
            }
            let rest: Vec<String> = args[2..]
                .iter()
                .enumerate()
                .filter(|(i, _)| *i + 2 != k && *i + 2 != k + 1)
                .map(|(_, a)| a.clone())
                .collect();
            let schedule = schedule(&rest)?;
            let (source, _) = xetal_gpu_mojo::emit(&loaded.checked, &schedule, &program_name(args.get(1))).map_err(|e| Error(e.0))?;
            print!("{source}");
            Ok(())
        }
        "kernel" | "explain" | "memory" => {
            let loaded = load(args.get(1), regions)?;
            let checked = &loaded.checked;
            let schedule = schedule(&args[2.min(args.len())..])?;
            let p = plan(checked, &schedule);
            if cmd == "kernel" {
                print!("{}", p.source);
            } else if cmd == "memory" {
                let m = xetal_gpu_opencl::memory::layout(&p);
                println!(
                    "logical_buffers {}\nphysical_buffers {}\nlogical_bytes {}\nphysical_bytes {}\nkernels {}\nkernel_source_bytes {}\nlaunches {}\nguards {}",
                    p.buffers.len(),
                    m.representatives.len(),
                    m.logical_bytes,
                    m.physical_bytes,
                    p.kernels.len(),
                    p.source.len(),
                    p.launches.len(),
                    p.guard_checks.len()
                );
            } else {
                print!("{}", explain(checked, &p));
                if !loaded.lines.is_empty() {
                    // The X_eTaL line each kernel came from.
                    println!("from:");
                    for k in &p.kernels {
                        let mut seen: Vec<&String> = Vec::new();
                        for v in &k.computes {
                            if let Some(line) = loaded.lines.get(v) {
                                if !seen.contains(&line) {
                                    seen.push(line);
                                }
                            }
                        }
                        println!("  {}: {}", k.name, seen.iter().map(|s| s.as_str()).collect::<Vec<_>>().join(" | "));
                    }
                }
            }
            Ok(())
        }
        "binary" => {
            // The program binary the device's OpenCL compiler hands back.
            let loaded = load(args.get(1), regions)?;
            let mut device = "opencl:0".to_string();
            let mut out: Option<String> = None;
            let mut rest: Vec<String> = Vec::new();
            let mut i = 2;
            while i < args.len() {
                match args[i].as_str() {
                    "--device" => {
                        device = args
                            .get(i + 1)
                            .cloned()
                            .ok_or_else(|| Error("--device needs a value (opencl:N)".into()))?;
                        i += 2;
                    }
                    "--out" => {
                        out = Some(args.get(i + 1).cloned().ok_or_else(|| Error("--out needs a file".into()))?);
                        i += 2;
                    }
                    _ => {
                        rest.push(args[i].clone());
                        i += 1;
                    }
                }
            }
            let index: usize = device
                .strip_prefix("opencl:")
                .and_then(|n| n.parse().ok())
                .ok_or_else(|| Error(format!("--device takes opencl:N (an OpenCL device), got `{device}`")))?;
            let schedule = schedule(&rest)?;
            let p = plan(&loaded.checked, &schedule);
            if p.kernels.is_empty() {
                return Err(Error("the program has no kernel to build (every output is a constant)".into()));
            }
            let b = program_binary(&p.source, index)?;
            println!(
                "device: opencl:{index} {} ({}; {}; driver {}; {})",
                b.device.name, b.device.vendor, b.device.version, b.driver_version, b.opencl_c_version
            );
            println!("kernels: {}", b.kernel_names);
            println!("CL_PROGRAM_BINARY_TYPE: {}", b.binary_type);
            println!("CL_PROGRAM_BINARY_SIZES: {} bytes", b.bytes.len());
            println!("CL_PROGRAM_BINARIES: {}", describe_bytes(&b.bytes));
            if !b.bytes.is_empty() {
                let head: Vec<String> = b.bytes.iter().take(16).map(|x| format!("{x:02x}")).collect();
                println!("first bytes: {}", head.join(" "));
                let strings = readable_strings(&b.bytes, 8);
                println!("readable strings of 8 characters or more: {}", strings.len());
                for s in strings.iter().take(40) {
                    println!("  {s}");
                }
                if strings.len() > 40 {
                    println!("  ... ({} more)", strings.len() - 40);
                }
            }
            println!("build log: {}", if b.build_log.is_empty() { "(empty)" } else { &b.build_log });
            if let Some(path) = out {
                std::fs::write(&path, &b.bytes).map_err(|e| Error(format!("--out {path}: {e}")))?;
                println!("written: {path} ({} bytes)", b.bytes.len());
            }
            Ok(())
        }
        "run" => {
            let loaded = load(args.get(1), regions)?;
            let checked = loaded.checked.clone();
            let mut device = "cpu".to_string();
            let mut binds: Vec<String> = Vec::new();
            let mut rest: Vec<String> = Vec::new();
            let mut timed = false;
            let mut repeat = 1usize;
            let mut ring = 0usize;
            let mut refresh = Vec::new();
            let mut advances = Vec::new();
            let mut save_repeats = None;
            let mut i = 2;
            while i < args.len() {
                match args[i].as_str() {
                    "--repeat" => {
                        repeat = args
                            .get(i + 1)
                            .and_then(|n| n.parse().ok())
                            .filter(|n| *n > 0)
                            .ok_or_else(|| Error("--repeat needs a positive integer".into()))?;
                        i += 2;
                    }
                    "--advance" => {
                        advances.push(batches::parse(
                            args.get(i + 1).ok_or_else(|| Error("--advance needs NAME=STEP".into()))?,
                        )?);
                        i += 2;
                    }
                    "--save-repeats" => {
                        save_repeats = Some(
                            args.get(i + 1)
                                .cloned()
                                .ok_or_else(|| Error("--save-repeats needs a directory".into()))?,
                        );
                        i += 2;
                    }
                    "--refresh" => {
                        refresh.push(
                            args.get(i + 1)
                                .cloned()
                                .ok_or_else(|| Error("--refresh needs an input name".into()))?,
                        );
                        i += 2;
                    }
                    "--ring" => {
                        ring = args
                            .get(i + 1)
                            .and_then(|n| n.parse().ok())
                            .filter(|n| *n > 0)
                            .ok_or_else(|| Error("--ring needs a positive slot count".into()))?;
                        i += 2;
                    }
                    "--device" => {
                        device = args
                            .get(i + 1)
                            .cloned()
                            .ok_or_else(|| Error("--device needs a value (cpu, opencl:N)".into()))?;
                        i += 2;
                    }
                    "--bind" => {
                        binds.push(args.get(i + 1).cloned().ok_or_else(|| Error("--bind needs NAME=items".into()))?);
                        i += 2;
                    }
                    "--time" => {
                        timed = true;
                        i += 1;
                    }
                    _ => {
                        rest.push(args[i].clone());
                        i += 1;
                    }
                }
            }
            let schedule = schedule(&rest)?;
            // The inputs the evaluator made, then the host's --bind over them.
            let mut inputs = loaded.inputs.clone();
            inputs.extend(bindings(&checked, &binds)?);
            for name in &refresh {
                if !inputs.contains_key(name) {
                    return Err(Error(format!("--refresh {name}: no bound input")));
                }
            }
            batches::validate(&inputs, &advances)?;
            if device == "mojo" && (!advances.is_empty() || save_repeats.is_some()) {
                return Err(Error("resident batch progression currently supports cpu/opencl only".into()));
            }
            if ring > 0 && !device.starts_with("opencl:") {
                return Err(Error("--ring keeps outputs resident on an OpenCL device (--device opencl:N)".into()));
            }
            let outputs = if device == "cpu" {
                let mut outputs = Vec::new();
                for n in 1..=repeat {
                    let start = std::time::Instant::now();
                    if n > 1 {
                        batches::advance(&mut inputs, &advances)?;
                    }
                    outputs = run(&checked, &inputs)?;
                    batches::save(save_repeats.as_ref(), n, &outputs)?;
                    if timed {
                        eprintln!("repeat {n} cpu time: total {:.3} ms", start.elapsed().as_secs_f64() * 1000.0);
                    }
                }
                outputs
            } else if let Some(n) = device.strip_prefix("opencl:") {
                let index: usize = n
                    .parse()
                    .map_err(|_| Error(format!("--device opencl:N takes a number, got `{device}`")))?;
                let first = std::time::Instant::now();
                let (mut session, initial) = Prepared::new(&checked, &plan(&checked, &schedule), &inputs, index)?;
                if timed {
                    // What the device's compiler gave each work-item, once.
                    let memory = session.kernel_private_memory()?;
                    if let Some((name, bytes)) = memory.iter().max_by_key(|(_, bytes)| *bytes) {
                        eprintln!("private memory: maximum {bytes} bytes a work-item ({name})");
                    }
                    for (name, bytes) in memory.iter().filter(|(name, _)| name.starts_with("region_")) {
                        eprintln!("private memory: {name} {bytes} bytes a work-item");
                    }
                }
                let mut frames = if ring > 0 { Some(session.ring(ring)?) } else { None };
                // With a ring, a frame is exported one repeat later, so its
                // read toward the host overlaps the next repeat's kernels.
                let mut pending: Option<(usize, usize)> = None;
                let mut outputs = Vec::new();
                for n in 1..=repeat {
                    let start = std::time::Instant::now();
                    let mut upload = 0.0;
                    if n > 1 {
                        batches::advance(&mut inputs, &advances)?;
                        let names: std::collections::HashSet<_> = refresh.iter().chain(advances.iter().map(|(name, _)| name)).collect();
                        for name in names {
                            upload += session.rebind(name, &inputs[name])?;
                        }
                    }
                    let mut st = match &mut frames {
                        Some(r) => {
                            let (slot, st) = session.run_ring(r)?;
                            if let Some((previous, m)) = pending.take() {
                                let (out, waited) = r.take(previous)?;
                                batches::save(save_repeats.as_ref(), m, &out)?;
                                if timed {
                                    eprintln!("repeat {m} export: waited {waited:.3} ms after later work");
                                }
                                outputs = out;
                            }
                            pending = Some((slot, n));
                            st
                        }
                        None => {
                            let (out, st) = session.run_timed()?;
                            outputs = out;
                            batches::save(save_repeats.as_ref(), n, &outputs)?;
                            st
                        }
                    };
                    st.upload_ms = if n == 1 { initial.upload_ms } else { upload };
                    st.setup_ms = if n == 1 { initial.setup_ms } else { 0.0 };
                    st.total_ms = if n == 1 { first.elapsed() } else { start.elapsed() }.as_secs_f64() * 1000.0;
                    if timed {
                        eprintln!(
                        "repeat {n} time: setup {:.3} ms, upload {:.3} ms, kernels {:.3} ms (device), launches {:.3} ms (host), download {:.3} ms, total {:.3} ms",
                        st.setup_ms, st.upload_ms, st.kernels_ms, st.launch_ms, st.download_ms, st.total_ms
                    );
                    }
                }
                if let (Some(r), Some((previous, m))) = (&mut frames, pending.take()) {
                    let (out, waited) = r.take(previous)?;
                    batches::save(save_repeats.as_ref(), m, &out)?;
                    if timed {
                        eprintln!("repeat {m} export: waited {waited:.3} ms at the end of the sequence");
                    }
                    outputs = out;
                }
                outputs
            } else if device == "mojo" {
                let name = program_name(args.get(1));
                let first = std::time::Instant::now();
                let prepared = xetal_gpu_mojo::host::Prepared::new(&checked, &schedule, &name).map_err(|e| Error(e.0))?;
                let mut outputs = Vec::new();
                for n in 1..=repeat {
                    let start = std::time::Instant::now();
                    let (out, time) = prepared.run_timed(&inputs).map_err(|e| Error(e.0))?;
                    outputs = out;
                    if timed {
                        eprintln!(
                            "repeat {n} mojo time ({}): build {:.3} ms, kernels {:.3} ms (device intervals), run {:.3} ms (context, uploads, kernels and downloads), total {:.3} ms",
                            prepared.info,
                            if n == 1 { prepared.built.as_secs_f64() * 1000.0 } else { 0.0 },
                            time.kernels_ms,
                            time.wall.as_secs_f64() * 1000.0,
                            if n == 1 { first.elapsed() } else { start.elapsed() }.as_secs_f64() * 1000.0
                        );
                    }
                }
                outputs
            } else {
                return Err(Error(format!(
                    "unknown device `{device}` (cpu, opencl:N from `xetal-gpu devices`, or mojo)"
                )));
            };
            // Printed in the program's order: the device's values and what the evaluator printed.
            let mut device = outputs.into_iter();
            for item in &loaded.printed {
                match item {
                    Printed::Device(_) => {
                        if let Some(out) = device.next() {
                            println!("{}", format::show(&out));
                        }
                    }
                    Printed::Host(text) => print!("{text}"),
                }
            }
            Ok(())
        }
        other => Err(Error(format!("unknown command `{other}`\n{USAGE}"))),
    }
}

/// The program's name for generated files: its file's stem, `program` otherwise.
fn program_name(path: Option<&String>) -> String {
    path.and_then(|p| std::path::Path::new(p).file_stem().map(|s| s.to_string_lossy().replace('-', "_")))
        .unwrap_or_else(|| "program".into())
}

/// `--float f32|f64 --int i32|i64 --work-group N --tile T`, the defaults otherwise.
fn schedule(args: &[String]) -> Result<Schedule> {
    // A file first (--schedule FILE), then the flags over it.
    let mut s = match args.iter().position(|a| a == "--schedule") {
        Some(k) => {
            let path = args.get(k + 1).ok_or_else(|| Error("--schedule needs a file".into()))?;
            let text = std::fs::read_to_string(path).map_err(|e| Error(format!("--schedule {path}: {e}")))?;
            Schedule::from_toml(&text).map_err(|e| Error(format!("--schedule {path}: {e}")))?
        }
        None => Schedule::default(),
    };
    let mut i = 0;
    while i < args.len() {
        let value = args.get(i + 1).ok_or_else(|| Error(format!("{} needs a value", args[i])))?;
        match args[i].as_str() {
            "--float" => {
                s.float = match value.as_str() {
                    "f32" => Width::W32,
                    "f64" => Width::W64,
                    other => return Err(Error(format!("--float takes f32 or f64, got `{other}`"))),
                }
            }
            "--int" => {
                s.int = match value.as_str() {
                    "i32" => Width::W32,
                    "i64" => Width::W64,
                    other => return Err(Error(format!("--int takes i32 or i64, got `{other}`"))),
                }
            }
            "--work-group" => {
                s.work_group = value
                    .parse()
                    .ok()
                    .filter(|n: &usize| n.is_power_of_two())
                    .ok_or_else(|| Error(format!("--work-group takes a power of two, got `{value}`")))?;
            }
            "--schedule" => {}
            "--tile" => {
                s.tile = value
                    .parse()
                    .ok()
                    .filter(|t: &usize| *t == 0 || t.is_power_of_two())
                    .ok_or_else(|| Error(format!("--tile takes 0 (no tiling) or a power of two, got `{value}`")))?;
            }
            other => return Err(Error(format!("unknown option `{other}`\n{USAGE}"))),
        }
        i += 2;
    }
    s.validate().map_err(|e| Error(format!("schedule: {e}")))?;
    Ok(s)
}

/// A program as loaded: checked, with the inputs the lowering had the
/// evaluator compute (an `.xtl` only), what it prints in order, and
/// the X_eTaL line each value came from.
struct Loaded {
    checked: Checked,
    inputs: HashMap<String, Array>,
    printed: Vec<Printed>,
    lines: HashMap<ValueId, String>,
    reasons: Vec<(String, String)>,
}

/// The program in FILE: an `.xir` parsed, an `.xtl` lowered from
/// X_eTaL source (its libraries beside it and on XETAL_PATH; a
/// statement outside the subset evaluated by the pinned xetal).
fn load(path: Option<&String>, regions: bool) -> Result<Loaded> {
    let Some(path) = path else { return Err(Error(USAGE.into())) };
    if path.ends_with(".xtl") {
        let lowered = if regions {
            let source = std::fs::read_to_string(path).map_err(|e| Error(e.to_string()))?;
            let p = std::path::Path::new(path);
            let dir = p
                .parent()
                .filter(|p| !p.as_os_str().is_empty())
                .unwrap_or(std::path::Path::new("."));
            let dir = std::fs::canonicalize(dir).unwrap_or_else(|_| dir.to_path_buf());
            xetal_gpu_lower::lower_source_regions(path, &source, &dir, true)
        } else {
            xetal_gpu_lower::lower_file_full(std::path::Path::new(path))
        }
        .map_err(|e| Error(format!("{path}: {e}")))?;
        let checked = check(lowered.program).map_err(|e| Error(format!("{path}: {e}")))?;
        return Ok(Loaded {
            checked,
            inputs: lowered.inputs,
            printed: lowered.printed,
            lines: lowered.lines,
            reasons: lowered.reasons,
        });
    }
    let src = std::fs::read_to_string(path).map_err(|e| Error(format!("{path}: {e}")))?;
    let program = text::parse(&src).map_err(|e| Error(format!("{path}:{e}")))?;
    let checked = check(program).map_err(|e| Error(format!("{path}: {e}")))?;
    let printed = checked.program.outputs.iter().map(|o| Printed::Device(*o)).collect();
    Ok(Loaded {
        checked,
        inputs: HashMap::new(),
        printed,
        lines: HashMap::new(),
        reasons: Vec::new(),
    })
}

fn describe(program: &Program, op: &Op) -> String {
    let line = text::print(&Program {
        values: vec![],
        outputs: vec![],
    });
    debug_assert!(line.is_empty());
    let name = |id| format!("%{}", program.value(id).name);
    match op {
        Op::Predicated { op, .. } => format!("predicated {op:?}"),
        Op::Region { kind, .. } => format!("region {kind:?}"),
        Op::Input => "input".to_string(),
        Op::Const(c) => format!("const ({} item{})", c.len(), if c.len() == 1 { "" } else { "s" }),
        Op::Map { op, args } => format!("map {op} {}", args.iter().map(|a| name(*a)).collect::<Vec<_>>().join(" ")),
        Op::Guard { cond, message } => format!("guard {} {message:?}", name(*cond)),
        Op::Select { cond, a, b } => format!("select {} {} {}", name(*cond), name(*a), name(*b)),
        Op::Reduce { op, arg, axis: None } => format!("reduce {op} {}", name(*arg)),
        Op::Reduce { op, arg, axis: Some(a) } => format!("reduce {op} axis={a} {}", name(*arg)),
        Op::Cast { op, arg } => format!("cast {} {}", op.to, name(*arg)),
        Op::Matmul { a, b } => format!("matmul {} {}", name(*a), name(*b)),
        Op::Take { n, axis, arg } => format!("take {n} axis={axis} {}", name(*arg)),
        Op::Drop { n, axis, arg } => format!("drop {n} axis={axis} {}", name(*arg)),
        Op::Rotate { axis, amounts, arg } => format!(
            "rotate axis={axis} {} {}",
            amounts.iter().map(|a| a.to_string()).collect::<Vec<_>>().join(" "),
            name(*arg)
        ),
        Op::Reshape { shape, arg } => format!("reshape {shape} {}", name(*arg)),
        Op::Lookup { axis, idx, arg } => format!("lookup axis={axis} {} {}", name(*idx), name(*arg)),
        Op::TopK { k, axis, arg } => format!("topk {k} axis={axis} {}", name(*arg)),
        Op::Concat { axis, a, b } => format!("concat axis={axis} {} {}", name(*a), name(*b)),
        Op::Ravel { arg } => format!("ravel {}", name(*arg)),
        Op::Table { op, a, b } => format!("table {op} {} {}", name(*a), name(*b)),
        Op::Transpose { perm: None, arg } => format!("transpose {}", name(*arg)),
        Op::Transpose { perm: Some(p), arg } => format!(
            "transpose {} {}",
            p.iter().map(|a| a.to_string()).collect::<Vec<_>>().join(" "),
            name(*arg)
        ),
    }
}

/// `NAME=1,2,3` or `NAME=@FILE` for each input, typed as the program
/// declares it.
fn bindings(checked: &Checked, binds: &[String]) -> Result<HashMap<String, Array>> {
    let mut inputs = HashMap::new();
    for b in binds {
        let Some((name, items)) = b.split_once('=') else {
            return Err(Error(format!("--bind takes NAME=items, got `{b}`")));
        };
        let Some(id) = checked.program.find(name) else {
            return Err(Error(format!("--bind {name}: no such value")));
        };
        if !matches!(checked.program.value(id).op, Op::Input) {
            return Err(Error(format!("--bind {name}: %{name} is not an input")));
        }
        let ty = checked.ty(id);
        let text = match items.strip_prefix('@') {
            Some(path) => {
                let bytes = std::fs::read(path).map_err(|e| Error(format!("--bind {name}: {path}: {e}")))?;
                if bytes.starts_with(binary::MAGIC) {
                    let a = binary::decode(&bytes)
                        .and_then(|a| binary::for_input(a, ty))
                        .map_err(|e| Error(format!("--bind {name}: {path}: {e}")))?;
                    inputs.insert(name.to_string(), a);
                    continue;
                }
                String::from_utf8(bytes).map_err(|e| Error(format!("--bind {name}: {path}: {e}")))?
            }
            None => items.replace(',', " "),
        };
        let toks: Vec<&str> = text.split_whitespace().collect();
        let data = match ty.scalar {
            Scalar::I32 | Scalar::I64 => Data::Int(parse_all(name, &toks)?),
            Scalar::F32 | Scalar::F64 => Data::Float(parse_all(name, &toks)?),
            Scalar::Bool => Data::Bool(parse_all::<u8>(name, &toks)?.into_iter().map(|x| x != 0).collect()),
        };
        let array = Array::new(ty.scalar, Shape(ty.shape.0.clone()), data).map_err(|e| Error(format!("--bind {name}: {e}")))?;
        inputs.insert(name.to_string(), array);
    }
    Ok(inputs)
}

fn parse_all<T: std::str::FromStr>(name: &str, toks: &[&str]) -> Result<Vec<T>> {
    toks.iter()
        .map(|t| t.parse::<T>().map_err(|_| Error(format!("--bind {name}: not a number: `{t}`"))))
        .collect()
}

/// Convert existing whitespace-separated weights without invoking an evaluator.
fn pack(args: &[String]) -> Result<()> {
    if args.len() != 4 {
        return Err(Error("pack takes f32|f64|i64 SHAPE INPUT.txt OUTPUT.xta".into()));
    }
    let scalar = match args[0].as_str() {
        "f32" => Scalar::F32,
        "f64" => Scalar::F64,
        "i64" => Scalar::I64,
        _ => return Err(Error("pack scalar must be f32, f64 or i64".into())),
    };
    let dims = if args[1] == "scalar" {
        vec![]
    } else {
        args[1]
            .split(',')
            .map(|d| {
                d.parse::<usize>()
                    .map_err(|_| Error("pack shape must be dimensions separated by commas, or scalar".into()))
            })
            .collect::<Result<Vec<_>>>()?
    };
    if dims.len() > 9 || dims.iter().try_fold(1usize, |n, d| n.checked_mul(*d)).is_none() {
        return Err(Error("pack shape exceeds rank or size limits".into()));
    }
    if std::path::Path::new(&args[2]) == std::path::Path::new(&args[3]) {
        return Err(Error("pack input and output must differ".into()));
    }
    let text = std::fs::read_to_string(&args[2]).map_err(|e| Error(format!("{}: {e}", args[2])))?;
    let toks: Vec<_> = text.split_whitespace().collect();
    let data = if scalar == Scalar::I64 {
        Data::Int(parse_all("pack", &toks)?)
    } else {
        Data::Float(parse_all("pack", &toks)?)
    };
    let a = Array::new(scalar, Shape(dims), data)?;
    let bytes = binary::encode(&a)?;
    use std::io::Write;
    // Do not replace an existing file, even through a symlink or hard link.
    let mut file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&args[3])
        .map_err(|e| Error(format!("{}: {e}", args[3])))?;
    file.write_all(&bytes).map_err(|e| Error(format!("{}: {e}", args[3])))
}
