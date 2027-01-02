# xetal-gpu-runtime

The OpenCL host runtime: find the devices, execute a plan on one of
them, read the results back.

```
xetal-gpu devices                                  # opencl:N, name, kind, version, units, work-group, memory, fp64
xetal-gpu run FILE.xir --device opencl:N [SCHEDULE] [--bind NAME=...]
xetal-gpu binary FILE.xir [--device opencl:N] [SCHEDULE] [--out FILE]   # what the compiler keeps of the kernels
```

What `execute` does, in order: picks the device (`opencl:N` counts
every device of every platform, in the order `devices` lists them);
refuses a plan that needs double precision on a device without it,
or a work-group larger than the device or the kernel allows (saying
which `--work-group` to pass); builds the plan's source with the
device's OpenCL compiler (its build log is the error when it
refuses); allocates every buffer of the plan in the element type the
schedule chose and uploads inputs and constants converted to it (an
X_eTaL Float to `float`, an Int to `long`, a Bool to `int`); runs the
launches in the plan's order on an in-order queue, each with its
global and local sizes; reads the outputs back and widens them to
the program's types (`float` to f64, `int` to Bool where the value is
a Bool).

The OpenCL library is loaded at run time (opencl3's `dynamic`
feature), so the tool builds and runs on a machine without OpenCL,
where `devices` reports none. The runtime's own tests run on device
0 when there is one and print that they were skipped otherwise.

## Timing

`execute_timed` returns the outputs and a `Stats`: milliseconds for
the setup (context, queue, compiling the kernels), the upload, the
kernels as the device measured them (the queue is created with
profiling on; each launch's event gives its start and end, summed),
the launches as the host waited for them (enqueue to `finish`), the
download, and the whole. `xetal-gpu run --time` prints it. `Prepared::new` compiles and uploads once. Its `run_timed` reuses
the context, kernels and buffers; setup and upload are zero on repeated
resident calls. `rebind` uploads one validated input while keeping the
others resident. Each run reads outputs back. Programs, shapes, schedules
and devices are fixed for a prepared session; construct another session
to change them. No application disk cache is implemented. See
[GPU sessions](../../docs/gpu-sessions.md) and the
[OpenBLAS comparison](../../docs/rtx5060-session-results.md).

## Platforms

- **macOS**: Apple's OpenCL (1.2, deprecated but present) is found
  without setup. This Mac: `Apple M1 Max (GPU, Apple; OpenCL 1.2), 32
  compute units, work-groups to 256, no fp64`, so the default
  schedule (Float as `float`) is the one that runs here. The Apple M3
  Pro is a target too (the plan's hardware table); its limits are
  recorded when it is first run.
- **Linux, NVIDIA cards** (the plan's hardware table): the driver's
  OpenCL (`libnvidia-opencl`; on Arch, `opencl-nvidia`) and an ICD
  loader (`ocl-icd`, or `ocl-icd-libopencl1` elsewhere); `clinfo`
  should list the card before `xetal-gpu devices` can. A board with
  several GPUs (the Tesla M10) lists each as a device of its own. As
  NVIDIA retires Kepler, Maxwell and Pascal (Quadro K4200, Tesla M10,
  P4), an older driver series may be needed for them (Kepler's is
  NVIDIA's legacy branch); the gpu-hardware saga records which
  driver serves each card, its OpenCL version and whether it has fp64.

On Arch Linux's RTX 5060 Ti (16 GB), NVIDIA 615.78.08 reports OpenCL
3.0 and supports these OpenCL C 1.2 kernels, 36 compute units,
work-groups to 1024, 48 KiB local memory and fp64. See
[the hardware results](../../docs/rtx5060-results.md) and
[the separate ML measurements](../../docs/rtx5060-ml-results.md).
When a sandbox hides the GPU, a device-free check skips GPU work;
run the checks with device access and use `just ml-bench
--require-device --output docs/rtx5060-ml-results.md` to require GPU
measurements and preserve the Mac's report.

## Sizes and timings

`just sizes` (`scripts/check-sizes.py`) generates Ints and Floats
into `work/sizes/`, runs an Accel program on them with the pinned
`xetal` (sum, largest, inner product, the pipeline, a Float sum and
inner product) and the same computation as an XIR program with
inputs bound to the same files, on the interpreter (exactly) and on
every device (Floats within 1e-5). The gate runs the two smaller
sizes and a 64 by 64 product. A size `mN` is an N by N product (Ints
in -9..9, exact; Floats in [0, 1)), its sum and largest item checked,
run on the device untiled and in 16 by 16 tiles. On this Mac,
whole-process times (each includes reading the data files, which
dominates the evaluator's small cases; the OpenCL runs include
compiling the kernels; speed is not a goal yet):

| work | xetal (s) | interpreter (s) | Apple M1 Max (s) | M1 Max, 16 by 16 tiles (s) |
| ---- | --------- | --------------- | ---------------- | -------------------------- |
| 1024 items | 0.07 | 0.00 | 0.08 | -- |
| 65536 items | 0.14 | 0.01 | 0.09 | -- |
| 1048576 items | 1.21 | 0.10 | 0.16 | -- |
| 64 by 64 product | 0.13 | 0.00 | 0.08 | 0.07 |
| 256 by 256 product | 3.48 | 0.04 | 0.08 | 0.09 |
| 512 by 512 product | 28.75 | 0.45 | 0.14 | 0.13 |

At 512 the M1 Max is about 200 times faster than this Mac's
evaluator for the whole program, as `docs/macros-and-extensions.md`
expects for products; tiling makes no difference yet at these sizes
on this device. The RTX 5060 Ti's table is `docs/rtx5060-results.md`
(0.30 s tiled against 55 s in that host's evaluator, 184 times).

A million-item reduction is three launches (4096 partials, 16, 1);
the Float sums agree with the evaluator's f64 right fold within
1e-5 although the device adds `float`s as a tree.

## Program binaries

`program_binary(source, index)` builds a source on device `index`
as `Prepared::new` does and asks the program back:
`CL_PROGRAM_BINARY_TYPE` in words, `CL_PROGRAM_BINARY_SIZES` and
`CL_PROGRAM_BINARIES` (the standard leaves their format to the
implementation), with the kernel names, the build log and the
device's driver and OpenCL C versions. `describe_bytes` names what
came back from its first bytes (LLVM bitcode, ELF, Mach-O, Apple's
binary property list, PTX text, text, or unrecognized) and
`readable_strings` lists the printable runs inside an opaque one.
`xetal-gpu binary` prints all of that and writes the bytes with
`--out`; `scripts/opencl-evidence.sh` captures a demo's whole set of
evidence (`docs/m1max-opencl-handoff.md`). What two drivers return:

| Driver | Type | Bytes |
| --- | --- | --- |
| Apple (M1 Max, OpenCL 1.2) | `executable` | a binary property list: the compile options and the source as lines, nothing compiled; a refused build logs `cl2Metal failed` |
| NVIDIA (per its documentation; the Arch lane captures it) | `executable` | PTX text for the kernels |

## Checked

`scripts/check-equiv.sh` runs every demo, lowered from its X_eTaL
source, on every device found and compares with the evaluator's
baseline: Ints exactly, Floats within a relative 1e-5 (the device
computes in `float` and reduces as a tree, the evaluator in f64 from
the right). On this Mac all twelve agree, and `-0.0` comes back as
`-0.0`, as the evaluator prints it. A Float beyond `float`'s range
(X_eTaL-ML's `1e300`) is refused at upload with the fix named, since
it would be infinity on the device and poison a row with NaN.

Runtime guards read a device-computed scalar Bool with a blocking read
between launch groups. Failure returns the original static message before
subsequent kernels are queued. Checks run again on repeated calls and
after rebinding; their synchronization cost is included in launch time.
A structured region's boundary reads one first-failing-lane cell that the
kernel reduces with atomic_min (i32::MAX while every lane passes), and
the failing lane's code only on a failure, instead of a flag per lane;
the first mapped lane's first executed failure is still the one reported,
and the next run after a failure restores the cell.

`Prepared::ring(N)` allocates a bounded ring of N device-resident output
slots with its own transfer queue; `run_ring` snapshots outputs
buffer-to-buffer after the launches and starts non-blocking reads that
overlap whatever the session runs next, and `FrameRing::take` waits only
for its slot's reads and returns the same arrays `run_timed` would. An
unexported slot is refused, never overwritten.

## Transient storage

Prepared sessions allocate a physical storage pool from the OpenCL plan's
logical lifetimes. Same-type buffers may share storage after the last
reader, including guard reads. Inputs/constants stay resident; outputs
stay live through readback. The queue remains in order, and generated
kernels overwrite their complete logical result. Rebinding inputs and
rerunning after a guard failure preserve those rules. The memory command
reports planned payload savings, excluding driver/kernel/event overhead.
