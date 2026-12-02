# Ray tracing on the Apple M3 Pro: what to measure, what to build

The plan for the M3 Pro (the user, 2026-12-02): run the existing ray
path on it, then add the Metal paths that can use what the M3
generation adds for ray tracing, each checked against the pinned
evaluator like every other backend. Nothing here has run on an M3 Pro
yet: every number below is the M1 Max's (`m1max-ray-results.md`) or
Apple's published figures, labeled as such.

## Where the ray tracer runs today

One X_eTaL program (the RayTrace and Glass libraries, X_eTaL-libraries
at `LIBRARIES_COMMIT`) is the renderer: pinhole camera, Moller-Trumbore
triangle tests, the nearest positive hit, shadow rays. It runs:

| Path | How | On a Mac |
| ---- | --- | -------- |
| CPU, evaluator | the pinned `xetal`, f64, strips in parallel (`just ray-hires-cpu --jobs N`) | the reference; 476 s for the 640 by 256 logo on the M1 Max (8 workers) |
| CPU, XIR interpreter | `xetal-gpu run --device cpu`, f32 or f64 | the matched f32 CPU side, not yet timed |
| GPU, OpenCL | XIR lowered to OpenCL C 1.2 (`components/opencl`), regions backend (`--regions`) | Apple's OpenCL translates the C to Metal compute kernels (`cl2Metal`); 0.21 s resident at 640 by 256, 0.89 s at 1280 by 512 on the M1 Max |
| GPU, Mojo | XIR to Mojo (`components/mojo`), built as a shared library | runs on Metal on the M1 Max for the Accel demos; the ray programs are not yet taken by this backend |

Neither GPU path can use the M3's ray-tracing hardware. That hardware
is reached only through Metal's ray-tracing API: acceleration
structures (`MTLAccelerationStructure`) and an `intersector` in a
Metal Shading Language kernel. OpenCL C and the Mojo kernels are
ordinary compute: the triangle tests are arithmetic in every thread,
as the X_eTaL source says.

## What the M3 generation offers, and what each needs here

| M3 feature | What it does | Needs from this repository |
| ---------- | ------------ | -------------------------- |
| Hardware ray tracing | BVH traversal and ray-triangle tests in fixed-function units, through Metal's ray-tracing API | a Metal backend that realizes the nearest-hit query with an acceleration structure (Saga 13 below); no gain through OpenCL or Mojo |
| Dynamic Caching | registers and on-chip memory given to each thread as it runs, not reserved for the worst case, so divergent kernels keep more threads in flight | nothing: every Metal kernel gets it, the ones `cl2Metal` makes included; it is measured by running the existing path (step `m3-baseline`) |
| Unified memory | CPU and GPU share one memory, so a buffer need not be copied | already shared on the M1; the OpenCL runtime's uploads and downloads are measured (6.8 to 13.1 ms download at 1280 by 512 on the M1 Max), not assumed free; a Metal backend can create buffers with `MTLResourceStorageModeShared` and the timings say whether a copy remains |
| Faster CPU cores | Apple: performance cores up to 30% and efficiency cores up to 50% faster than M1 | nothing: the evaluator and interpreter paths run faster or not, measured by the same commands |

Apple's figures (up to 2.5 times faster rendering than the M1 in apps
using hardware ray tracing; the CPU percentages above) are Apple's
claims for its own workloads. They are quoted here as claims, never
as results. An M3 Pro also has fewer GPU cores (14 or 18) than the M1
Max (24 or 32) or the M1 Ultra (48 or 64), so on the OpenCL path it
may well be slower than the M1 Max; only the measurement decides.

## Detecting the device

`xetal-gpu devices` lists what the runtime finds. For the M3 Pro it
records, in the hardware table of `plan.md`:

- the OpenCL device name, version, fp64 (expected absent, as on the
  M1 Max) and work-group limit, from `xetal-gpu devices` and `clinfo`;
- the Mojo device, if the pinned Mojo finds one;
- from a Metal backend, once it exists: the device name, its family
  (`supportsFamily(MTLGPUFamilyApple9)` is the M3 generation, Apple8
  the M2, Apple7 the M1) and `supportsRaytracing`.

Hardware ray tracing is chosen by data, never inferred from a name
(the same rule as X_eTaL-graphics' P10): a schedule says
`intersect = "metal-rt"`, and the runtime refuses it, with what it
found, on a device without ray-tracing support. Nothing falls back
silently: a run says which path traced its rays.

## Design: hardware intersection without a second renderer

The ray-tracing plan's rules stay: the algorithm is X_eTaL source, the
same source runs on CPU and GPU, there are no hand-written kernels or
IR twins, and no native renderer hides behind an extension. Hardware
ray tracing fits only as a realization of an operation the source
already states. The proposal, to be confirmed with the user before
step `metal-rt-query` starts:

1. The nearest-hit query (rays against a triangle set: for each ray,
   the index of the nearest positive hit and its distance) becomes a
   recognized XIR operation, as TopK is. Its definition stays the
   RayTrace library's X_eTaL function, which the lowering already
   inlines today; the operation is recognized from that function, not
   from a new language primitive.
2. Every backend can realize it the way it does now (Moller-Trumbore
   over batches). The Metal backend may instead build an acceleration
   structure from the triangles and answer the query with an
   `intersector`, when the schedule says `intersect = "metal-rt"`.
3. Equivalence is checked as for any operation: the hit indices exact
   except at ties and grazing hits, distances within the f32 bound,
   and the images against the evaluator's, with the differing pixels
   counted and described as in `m1max-ray-results.md`.
4. The cost is reported honestly: building the acceleration structure
   is part of cold and per-frame time when the geometry moves.

The alternatives considered: hand-written Metal ray-tracing kernels
beside the X_eTaL source (rejected: two renderers, the rule against
hand kernels); a language primitive for intersection (rejected: the
library expresses it; the lint and asks rules reserve the language for
what libraries cannot say); a Metal ray-tracing extension in
X_eTaL-extensions (rejected: a native renderer behind an extension,
and the extensions' bridge is text).

## Steps

Saga 13 (`gpu-metal`) in `plan.md`; the first step is Saga 10's
`apple-m3-pro`, extended to the ray path.

| # | Step | Delivers | Needs |
| - | ---- | -------- | ----- |
| 0 | m3-baseline | on the M3 Pro: `just gate`, `just sizes`, `just offload`; the hardware table's row; `apple-m1-max.toml` confirmed or a schedule of its own; the ray path as on the M1 Max (`just ray-check-device opencl:0`, `just ray-image-pair`, `just ray-render-regions` at 640 by 256 and 1280 by 512 with `--repeat 3`, `just ray-hires-cpu` at 640 by 256) into `docs/m3pro-ray-results.md`, beside the M1 Max's numbers, with the same three cautions | the M3 Pro; no code |
| 1 | m3-profile | one 1280 by 512 render traced in Xcode Instruments (Metal System Trace): the kernel times Apple's OpenCL events do not report, the launch gaps (about 50 us a launch on the M1 Max, times about 1500 launches), any CPU-GPU waits; the trace kept under `work/`, its findings in the results document | Xcode on the M3 Pro |
| 2 | metal-backend | `components/metal`: XIR to Metal Shading Language, a host runtime (buffers in shared storage, pipelines cached in an `MTLBinaryArchive` so a process does not pay `cl2Metal`'s 3 to 12 s again), true GPU timestamps; selected as `--device metal:N`; every Accel demo and the 16 by 8 ray pair against the evaluator, on the M1 Max and the M3 Pro | a Mac; the same IR, no new semantics |
| 3 | metal-rt-query | the nearest-hit query as an XIR operation recognized from the library function, realized by the Metal backend with an acceleration structure and an `intersector` under `intersect = "metal-rt"`; refused with the device's answer where `supportsRaytracing` is false | the design above confirmed by the user |
| 4 | metal-rt-results | the logo at 640 by 256 and 1280 by 512, and a larger mesh, on four paths (OpenCL, Metal compute, Metal with ray tracing on the M1 Max, the same on the M3 Pro): resident and cold times, acceleration-structure build time, pixels against the evaluator; what the M3's hardware gives is the M3 Pro's Metal-RT column against the M1 Max's | steps 2 and 3 |

Fewer launches help Apple's driver more than NVIDIA's whichever path
runs (`m1max-ray-results.md`), so the launch-count work already
planned (`ray-performance.md`, structured regions) stays first in
importance for the OpenCL path.

## For Claude on the M3 Pro

Clone this repository, then:

```sh
just xetal
just xetal-libraries
just build
just gate
xetal-gpu devices
```

Then step `m3-baseline`. Record the machine itself (`system_profiler
SPHardwareDataType SPDisplaysDataType`: chip, CPU and GPU core
counts, memory, macOS) in the results document, and run every recipe
that calls `python3` with a `uv venv` first on the PATH, as on the M1
Max. Keep the M1 Max's documents unchanged; write the M3 Pro's beside
them.
