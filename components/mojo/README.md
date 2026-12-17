# xetal-gpu-mojo

The Mojo backend: from a checked XIR program to Mojo source, built as a
shared library by the Mojo compiler, loaded with `dlopen`, and run on
this machine's GPU through Mojo's `DeviceContext` (Metal on Apple
silicon, CUDA on NVIDIA, HIP on AMD; the emitter does not know which).
A second backend of the same IR beside `components/opencl`, ported from
`modular-fork/rust-demo`, the first proof that Rust can write Mojo a
person could keep. It reads the same schedule (plan A6: the element
widths), so one program and one schedule run on either backend.

```
xetal-gpu run FILE.xtl --device mojo [--time]      # lower, emit, build, run on the GPU
xetal-gpu kernel FILE.xtl --backend mojo           # the Mojo source it would build
```

`xetal-gpu devices` lists `mojo` with its API and GPU name when the
compiler is installed and its default GPU opens. With no compiler, Mojo
checks skip explicitly; an installed compiler that fails discovery reports
an error. `scripts/check-equiv.sh` checks all source demos against the
evaluator on CPU, OpenCL and Mojo, untiled and with tile size 8.

The Gpu facade selects Mojo with `gp:r_un -2` (`-1` is CPU, nonnegative
numbers are OpenCL indices). The same accelerate macro accepts
`"mojo float float" gp:a_ccel< "{ x w -> ... }"`, or `"mojo"` for all
Float inputs. The original kinds without a backend prefix use OpenCL 0.
`gp:k_ernel` returns the selected backend's source.

`--time` reports the sum of device intervals around individual kernel
launches using the pinned `DeviceContext.execution_time` API, in addition
to build, call and total times. Each kernel is compiled before its timer;
allocations, uploads and downloads stay outside the device intervals.
The timer synchronizes each launch and adds profiling overhead, so these
intervals are not an uninstrumented throughput measurement. The wall
time includes the context, transfers and execution. `--repeat` keeps the
library loaded; Mojo still allocates buffers and uploads inputs every
call, including `gp:r_erun -2`. OpenCL retains its resident-buffer behavior.

## The toolchain

`scripts/mojo.sh` (`just mojo`) installs the MAX nightly pinned in
`MOJO_VERSION` with `uv` into the gitignored `work/mojo/.venv` and
links `bin/mojo`; the `max` wheel carries the Mojo compiler, its
standard library and the `max.gpu` package the kernels import. The
host finds the compiler as `XETAL_GPU_MOJO`, else `bin/mojo` of the
repository holding the tool, else `mojo` on the path, and says what
to run when none is there. On macOS the Metal toolchain is needed
(`xcodebuild -downloadComponent MetalToolchain`); on Linux an NVIDIA
driver 580 or newer, or `MODULAR_NVPTX_COMPILER_PATH` pointing at a
CUDA toolkit's `ptxas` (rust-demo's `doc/porting-arch-rtx5060.md`).
Mojo on NVIDIA goes through the CUDA driver: no CUDA is written here,
but the without-CUDA claim of this repository rests on the OpenCL
backend, and every result names its backend.

## What the emitter decides

- **Fusion.** Consecutive elementwise values (map, select, cast) of
  one length become one kernel, `stageN`, one thread per element, each
  value a variable, a buffer read as `b_name[i]` (`[0]` for a single
  value extended over the stage), a scalar constant a literal. Only
  the values an output or a later step reads are written to buffers.
- **Types.** The schedule's widths: Float as `Float32` (`Float64`
  when asked), Int as `Int64` (`Int32` when asked), Bool as `Bool` in
  registers and `Int32` 0 or 1 in buffers. `idiv` and `mod` are
  Mojo's `//` and `%` (floored, as X_eTaL's), a Float to Int cast takes
  `floor`, a number to Bool is `!= 0`.
- **Reductions.** A whole-array reduction is one kernel per operation
  and element type (`reduce_add_float32`): a block folds 256 items as
  a tree in shared memory and writes its partial; a pass per 256-fold
  until one value is left (8 items are one pass, 70,000 are three).
  The fold order differs from the evaluator's right fold, so Float
  results agree within a tolerance, Ints exactly.
- **Axes and array structure.** Axis reductions use one thread per result
  and fold a possibly strided line from the right, as the evaluator does.
  Tables, take/drop along any axis, ravel and arbitrary transposes use
  indexed reads. Untiled inner products use one thread per output with a
  right fold over products; tiled products are described below.
  Different array lengths split fused
  stages, with intermediate buffers carrying values between them.
- **The ABI.** The generated file exports `xir_init` (the Mojo
  runtime, 1 when the build targets a GPU), `xir_device_info`
  (`api=metal;name=Apple M1 Max`) and `xir_run(inputs, outputs, kernels_ms, why, cap)`: the
  program's inputs in order, then the constants the host uploads
  (every constant with more than one written item, so a weight matrix
  is never source text), host pointers to `f64` Float, `i64` Int, and
  `i32` Bool arrays,
  converted to the scheduled device width inside. Ints beyond 2^53
  retain every bit when the schedule selects i64. A build is cached
  under `work/mojo-cache/` by the source's hash and the compiler, so a
  program builds once (about 2.6 s on the M1 Max) and loads after.
- **Errors.** When the device fails, `xir_device_info` and `xir_run`
  write Mojo's message into a buffer of the host's, and the error
  names the library and gives it (nothing is printed to standard
  output).
- **The gathers and top-k** (2026-10-26): a lookup reads its position from
  the positions' buffer (from 1, clamped on the device, since a device
  cannot refuse; a bound input's stray position is refused by the host
  first with the evaluator's message), a rotation one copy per amount
  with each shift reduced to 0..len at emit time, a reshape cycles the
  argument's items, a concatenation picks its side per item (a single
  value joins as one item), and the TopK operation finds its line's
  k-th largest distinct value in each thread (the largest below the
  last, k - 1 times; the least when the line has fewer) and marks the
  items at or above it.
- **Tiles.** Under a schedule with `tile = T` (plan A6) an inner
  product is `tiled_<name>`: a block of T * T threads per result tile,
  a tile of each argument staged in shared memory per step along the
  inner axis, the steps from the last to the first and the products in
  a tile from the last to the first, so the fold is still the
  evaluator's. `tile = 0` keeps one thread per item.
- **Nothing refused.** Every operation of the IR is taken now;
  `tests/expected/refused.txt` is empty and stays pinned so a new IR
  operation the emitter lacks shows there.

## Threads, and finding a crash in Mojo's runtime

**One call at a time.** Mojo's `DeviceContext` is not safe to use from
several threads at once, even through separate libraries: the process
dies with SIGSEGV, SIGTRAP or SIGABRT inside `libAsyncRTMojoBindings`
or Metal. So every call into a generated library (load, init, device
info, run, unload) holds one lock of the process (`src/calls.rs`).
Callers may use any number of threads; their runs take turns, and a
run's time does not count the wait. Separate processes are unaffected.
Another copy of Mojo's runtime in the same process, outside this
crate, is not covered.

Measured on the Apple M1 Max (Mojo of `MOJO_VERSION`
26.7.0.dev2026101305, 2026-12-17), 25 processes of 8 threads, 10
rounds each:

| Calls the threads repeat | Calls that take the lock | Processes that crashed |
| --- | --- | --- |
| load, init, info, run, unload | all (the default) | 0 of 25 |
| the same | none | 13 of 25 |
| init alone | none | 0 of 25 |
| info (opens the device) | none | 13 of 25 |
| info, the device opened once before | none | 0 of 25 |
| run | none | 20 of 25 |
| run, the device opened once before | none | 12 of 25 |
| load, init, info, run, unload | info and run only | 0 of 25 |

So two things race: the first opening of the device, and running.
Opening it once at the start would cure only the first. NVIDIA has not
been measured.

**The tools.** For the next crash, or to see whether a new Mojo still
needs the lock:

- `XETAL_GPU_MOJO_TRACE=1` before any command writes a line as each
  call starts (`>`) and ends (`<`): time, thread, call, library. The
  lines get past the test harness's capture, so after a crash the
  calls with no end are the ones that were running.
- `just mojo-stress` makes the table's rows: it runs the calls in
  processes of its own, checks the answers, and prints each crashed
  process's signal, the calls running and what Mojo said. Options:
  `--calls`, `--threads`, `--rounds`, `--processes`, `--shared`,
  `--warm`, `--serialize LIST`, `--trace`.
- `just mojo-crash` runs the same under `lldb` until it crashes, and
  prints the crashed thread's backtrace; every thread's goes to
  `work/mojo-crash.txt`.
- `XETAL_GPU_MOJO_SERIALIZE` names the calls that take the lock (`all`,
  `none`, or some of `load,init,info,run,unload`). Anything but `all`
  can crash: it is for these experiments only.

A library is built beside its place in the cache and moved there
whole, so threads and processes that build the same program at once
never load half of it.

## Checked

`tests/demos.rs` lowers every demo in `libs/*/demos/`: a taken one
has its Mojo source pinned in `tests/expected/<name>.mojo`
(`XETAL_BLESS=1 cargo test` rewrites after a reviewed change), a
refused one its reason. With the toolchain present, each taken demo
is built and run on this machine's GPU and must give the evaluator's
baseline within 1e-5; without it, the test says it skipped that part.
On the Apple M1 Max (Metal, Mojo 1.2.0.dev2026101305, 2026-10-16)
saxpy, threshold, reduce-sum, pipeline and vector-add agree with the
evaluator; a build takes about 2.6 s, a run about 3.5 ms including
the device context, uploads and downloads.

On the RTX 5060 Ti (CUDA driver 615.78.08, the same Mojo pin,
2026-10-16), the same five demos agree. Cold builds take 4.25 to
4.78 seconds; first library calls take 389 to 593 ms, repeated calls
in the same process 0.050 to 0.094 ms. These are single samples with
different startup and warmup costs, not a throughput comparison
between the cards. [The RTX report](../../docs/rtx5060-mojo-results.md)
includes outputs, total times and reproduction commands.

On the RTX 5060 Ti, 2026-10-23, eleven source demos pass: the original
five plus axis-reduce, host-data, matmul, tiny-net, topk and transpose.
The mixed host/device output of host-data is compared in source order.
Additional interpreter comparisons cover exact i64 values beyond 2^53
through bound inputs and uploaded constants, Bool outputs and tables,
floored casts, strided reductions on every axis of a rank-3 array,
singleton reductions, later-axis slices, empty results, and i32 schedules.
These are correctness checks; the October 16 timings above describe
the earlier five-demo implementation.

On the Apple M1 Max (Metal, the same Mojo pin, 2026-10-23) the same
eleven demos and the three semantics tests pass; since 2026-10-26 all
thirteen do (lookup and windows added), with a fourth device test of
the structural operations against the interpreter (concat with a
single value and along a later axis, the TopK operation with ties and
short lines, reshape cycling and filling, rotations by negative and
oversized amounts, lookups with bound positions and a stray one
refused, products of 5 by 7 and 7 by 3 untiled and in 4 by 4 tiles,
Ints exact). The product demos agree under `--tile 16` too. A cold build takes
1.0 to 1.2 s (topk 1.7 s), a run 3 to 5 ms (topk 8 to 10 ms), the
whole command 50 to 60 ms with the library cached:
[the M1 Max report](../../docs/m1max-mojo-results.md).

On the RTX 5060 Ti, 2026-11-06, all thirteen source demos pass through
both OpenCL and Mojo with the default schedule and tile size 8. The
facade/macro and CLI regressions check Mojo selection, typed lookup,
shape changes, repeated calls, timing, rebinding, schedule changes and
switching among CPU, OpenCL and Mojo. Current timing instrumentation has
not yet been rerun on the Mac; the October Mac results predate it.

## An example to show

The tiny network is X_eTaL source with weights read as data. Show its
evaluator output, its generated Mojo, and its GPU result:

```sh
just demo-lib Accel tiny-net
just mojo-kernel libs/Accel/demos/tiny-net.xtl
just run-mojo libs/Accel/demos/tiny-net.xtl
```

The last command reports the device and build/run times. The same source
also runs through OpenCL; no backend choice appears in the model itself.
Compilation is cached after the first build. These small examples show
correct translation and execution, not a speed advantage over the CPU.

Runtime guard stages synchronize a scalar device Bool before subsequent
kernels. A distinct return code maps back to the original message on the
host. Unused/constant guards remain active. Constant/guard-only programs
probe DeviceContext at runtime because they may compile no GPU kernel;
materialized Bool constants use Int32 buffer values.

The opt-in structured regions introduced for OpenCL are explicitly refused
by Mojo until a corresponding emitter is validated. Ordinary lowering keeps
the existing operation set and behavior; --regions is not a Mojo option.
