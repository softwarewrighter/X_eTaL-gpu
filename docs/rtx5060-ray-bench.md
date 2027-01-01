# Ray-tracing benchmark: logo scene, CPU versus RTX 5060 Ti

Measured 2027-01-01. The GPU runs the regions logo program (the
scalar channel adapter traces each pixel three times). The matched
CPU baselines run that exact source: the pinned evaluator (about
1.3 seconds a pixel on it, so tiny sizes only) and the XIR
interpreter (compiled Rust, one thread, f64). The plain-source
evaluator rows run the production full-frame program, which traces
each pixel once, so its comparison against the GPU is biased
against the GPU and is labeled with its different source shape.
One sample per pixel, angle 0, seed 1. Raw pixels were verified
before every timing (see Correctness). Medians with min..max
spread; speedup is CPU median / GPU median, slowdowns included.

## Environment

- CPU: Intel(R) Xeon(R) W-2135 CPU @ 3.70GHz (12 hardware threads; the XIR
  interpreter uses one thread); both CPU implementations are f64
- GPU: opencl:0  NVIDIA GeForce RTX 5060 Ti (GPU, NVIDIA Corporation; OpenCL 3.0 CUDA), 36 compute units, work-groups to 1024, 15901 MB, fp64
- NVIDIA driver: 620.70.06, NVIDIA GeForce RTX 5060 Ti
- Platform: Linux-7.3.4-arch1-2-x86_64-with-glibc2.44
- Pins: X_eTaL `d13606771`, libraries `dc65b9e23`
- Warm repeats per GPU point: 5 (after one cold repeat);
  CPU points: up to 3 process repeats, interpreter repeats as shown

## Wall time, milliseconds (median, min..max)

| Resolution | Evaluator, regions source (process) | Interpreter, regions source (render) | Evaluator, plain source (process) | GPU f64 warm | GPU f32 warm |
| --- | --- | --- | --- | --- | --- |
| 16x8 | 124496.3 (123545.8..124940.3) | 14088.7 (13975.7..14201.7) | 5836.8 (5803.1..5860.8) | 35.1 (34.9..35.5) | 20.1 (19.9..219.6) |
| 32x16 | not run (capped) | 56808.4 (56171.3..57445.4) | 17644.7 (17426.4..17951.2) | 135.3 (35.2..135.6) | 20.1 (19.8..319.6) |
| 160x64 | not run (capped) | 1126387.3 (1124706.2..1128068.5) | 305904.8 (305623.9..306666.5) | 336.6 (260.3..396.3) | 21.6 (21.3..220.7) |
| 320x128 | not run (capped) | not run (capped) | 1354568.4 (1351571.5..1363112.6) | 656.9 (559.8..877.2) | 56.4 (25.2..323.4) |
| 640x256 | not run (capped) | not run (capped) | 5690258.2 (5689180.2..5691678.0) | 860.2 (860.0..862.3) | 339.3 (200.8..639.8) |
| 1280x512 | not run (capped) | not run (capped) | not run (capped) | 3901.9 (3536.6..4152.8) | 449.6 (419.6..643.9) |

## Speedup (CPU median / GPU f64 warm median)

| Resolution | Interpreter vs GPU (matched source and f64) | Evaluator regions vs GPU (matched source, process wall) | Evaluator plain vs GPU (different source shapes) |
| --- | --- | --- | --- |
| 16x8 | 401.8x | 3550.2x | 166.4x |
| 32x16 | 419.9x | - | 130.4x |
| 160x64 | 3346.5x | - | 908.9x |
| 320x128 | - | - | 2062.1x |
| 640x256 | - | - | 6615.3x |
| 1280x512 | - | - | - |

Evaluator columns are whole-process wall time (load, parse,
evaluate, print); the interpreter column is render wall after one
load/lower; GPU columns are resident warm repeats. The plain
column's program traces each pixel once while the GPU program
traces it three times, so that speedup understates the GPU.

## GPU phase breakdown, milliseconds

| Resolution | Width | Cold setup | Cold upload | Warm kernels (device events) | Warm launches (host) | Warm readback | Warm total |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 16x8 | f64 | 1315 | 84.4 | 22.0 (21.9..22.2) | 34.1 (33.9..34.5) | 0.0 (0.0..0.0) | 35.1 (34.9..35.5) |
| 16x8 | f32 | 750 | 86.5 | 7.0 (6.9..14.2) | 19.2 (19.0..218.5) | 0.0 (0.0..0.0) | 20.1 (19.9..219.6) |
| 32x16 | f64 | 965 | 140.7 | 25.0 (22.0..25.2) | 134.2 (34.3..134.5) | 0.0 (0.0..0.0) | 135.3 (35.2..135.6) |
| 32x16 | f32 | 748 | 79.9 | 6.9 (6.8..28.1) | 19.2 (19.0..318.5) | 0.0 (0.0..0.0) | 20.1 (19.8..319.6) |
| 160x64 | f64 | 1003 | 129.5 | 77.4 (75.2..83.2) | 322.9 (246.0..390.4) | 4.7 (1.7..13.1) | 336.6 (260.3..396.3) |
| 160x64 | f32 | 945 | 134.2 | 8.0 (7.9..16.2) | 20.4 (20.2..219.4) | 0.2 (0.2..0.3) | 21.6 (21.3..220.7) |
| 320x128 | f64 | 1117 | 7.1 | 240.5 (237.1..244.0) | 636.8 (543.7..860.6) | 15.1 (3.8..34.0) | 656.9 (559.8..877.2) |
| 320x128 | f32 | 1003 | 153.5 | 11.4 (11.2..21.0) | 40.1 (23.6..321.7) | 0.7 (0.7..15.5) | 56.4 (25.2..323.4) |
| 640x256 | f64 | 957 | 156.3 | 843.3 (843.2..843.7) | 856.3 (856.1..857.1) | 2.7 (2.7..4.0) | 860.2 (860.0..862.3) |
| 640x256 | f32 | 1065 | 8.7 | 47.1 (33.9..68.8) | 335.9 (177.1..636.2) | 2.5 (2.5..22.5) | 339.3 (200.8..639.8) |
| 1280x512 | f64 | 937 | 242.1 | 3348.8 (3341.8..3366.3) | 3690.5 (3524.4..3889.9) | 10.9 (10.2..285.4) | 3901.9 (3536.6..4152.8) |
| 1280x512 | f32 | 1271 | 84.7 | 100.1 (95.2..106.9) | 392.3 (353.8..558.8) | 62.1 (45.4..83.9) | 449.6 (419.6..643.9) |

Host image encoding (PNG and TIFF from the f64 display array) is
excluded from every render time above:

| Resolution | Image encode (host) |
| --- | --- |
| 16x8 | 6.3 ms |
| 32x16 | 7.3 ms |
| 160x64 | 33.1 ms |
| 320x128 | 81.5 ms |
| 640x256 | 225.7 ms |
| 1280x512 | 928.4 ms |

## Correctness (checked before timing, worst relative error)

| Resolution | f32 tie flips (beyond 1e-4, must be under 0.1%) | GPU f64 vs interpreter (1e-12) | Interpreter vs evaluator (1e-12) | GPU display vs plain evaluator (1e-9) |
| --- | --- | --- | --- | --- |
| 16x8 | 0 of 384 | 2.28e-16 | 0.00e+00 | 2.18e-16 |
| 32x16 | 0 of 1536 | 2.43e-16 | - | 1.73e-16 |
| 160x64 | 0 of 30720 | 1.72e-15 | - | 8.60e-16 |
| 320x128 | 27 of 122880 | - | - | 5.21e-16 |
| 640x256 | 90 of 491520 | - | - | 2.08e-15 |
| 1280x512 | 375 of 1966080 | - | - | - |

The reference cascades by cost: the evaluator is the specification
where it runs; above its cap the interpreter (itself checked
against the evaluator at the smaller sizes) carries the f64
reference; the plain-source evaluator display checks the GPU
display through the largest size it runs; f32 is always checked
against f64, where a flipped element is a visibility tie at a
silhouette or shadow edge resolved differently in f32 (the rest
agree within 1e-4). The one-work-item retained region kernel (VizForge's
ask VG4, the execution-granularity work in
[ray-performance](ray-performance.md)) bounds the warm GPU times;
these are honest measurements of today's serial-over-rays kernels,
not of a parallel tracer.

Reproduce with `just ray-bench-run`; the raw evidence is
[docs/evidence/rtx5060-ray-bench.json](evidence/rtx5060-ray-bench.json)
and `just ray-bench-check` verifies this report against it.
