# X_eTaL-gpu tasks. Recipes call scripts/*.sh, which hold the logic and
# work without just too. `just` alone lists the recipes.

set positional-arguments

# List the recipes
default:
    @just --list

# Get and build xetal at the known-good commit in XETAL_COMMIT (clone in work/xetal, binary bin/xetal)
xetal:
    @scripts/xetal.sh

# Get the committed general libraries used for ray-tracing integration
xetal-libraries:
    @scripts/xetal-libraries.sh

# Check pinned Vector3/RayTrace CPU examples against their upstream baselines
ray-check-cpu:
    scripts/ray-check-cpu.sh

# Require all committed diagnostic renderer outputs on CPU and the requested GPU
ray-check-device device="opencl:0":
    bash scripts/ray-check-device.sh "$1"

# Render the original logo with the CPU evaluator; write uncompressed TIFF and PNG
ray-render-cpu *args:
    python3 scripts/ray-render-cpu.py {{args}}

# Render the opaque/mirror sphere and crystal composition diagnostic
ray-glass-composition *args:
    python3 scripts/ray-render-cpu.py --scene glass --width 64 --height 64 --output work/ray-glass/composition {{args}}

# Render a seamless low-resolution CPU vane recording and TIFF master frames
ray-animate-cpu *args:
    python3 scripts/ray-animate-cpu.py {{args}}

# Curate completed rendered media as reproducible inputs to the published gallery
ray-stage-media:
    python3 scripts/stage-ray-media.py

# Validate the reference-inspired Scene v2 solids and glass preflight.
ray-test-glass-scene:
    python3 scripts/test-glass-scene.py

# Verify stationary X, correct rotation pivot and a seamless full turn
ray-test-scene:
    python3 scripts/test-ray-scene.py

# Check curated video/master pixels and provenance
ray-test-media:
    python3 scripts/test-ray-media.py

# Check the built gallery in installed Chromium
ray-test-page *args:
    python3 scripts/test-ray-page.py {{args}}

# Validate host pixel encoding without running a renderer
ray-test-image:
    python3 scripts/test-ray-image.py

# Pin a newer X_eTaL: a committed ref of ../X_eTaL (default HEAD) into XETAL_COMMIT, built; then test and commit it on its own
xetal-pin ref="HEAD":
    scripts/xetal-pin.sh "$1"

# The pinned X_eTaL: XETAL_COMMIT and the binary's own report
xetal-version:
    @cat XETAL_COMMIT
    @"$(scripts/xetal.sh)" --version

# Evaluate an expression with the pinned xetal, every library on XETAL_PATH: just eval "'+ r_/ 1 2 3"
eval expr:
    @scripts/xt eval -e "$1"

# The Core IR of an expression (what the accelerator lowering starts from): just core "2 * 1 2 3"
core expr:
    @scripts/xt core -e "$1"

# Get and build xetal-x, X_eTaL-extensions' bridge host, at XETAL_EXTENSIONS_COMMIT (clone in work/xetal-extensions, bin/xetal-x)
xetal-x:
    @scripts/xetal-extensions.sh

# Pin a committed ref of ../X_eTaL-extensions (default HEAD) in XETAL_EXTENSIONS_COMMIT and build it; commit it on its own
extensions-pin ref="HEAD":
    scripts/xetal-extensions.sh --pin "$1"

# Build the gpu extension beside xetal-x (extensions/gpu)
gpu-ext:
    @scripts/gpu-ext.sh

# The gpu extension's facade tests (reg-rs with xetal-x; device tests skipped without a device)
test-ext:
    scripts/test-ext.sh

# Get X_eTaL-ML at XETAL_ML_COMMIT (clone in work/xetal-ml): its benchmarks and models run here
xetal-ml:
    @scripts/xetal-ml.sh

# The pinned Mojo toolchain (MOJO_VERSION) into work/mojo/.venv, linked as bin/mojo; --check only reports
mojo *args:
    scripts/mojo.sh "$@"

# A demo on the GPU through the Mojo backend, timed: just run-mojo libs/Accel/demos/saxpy.xtl
run-mojo FILE *args: build
    shift; XETAL_PATH="$(scripts/libs.py path)" target/release/xetal-gpu run {{FILE}} --device mojo --time "$@"

# What the device's OpenCL compiler keeps of a program's kernels (CL_PROGRAM_BINARIES): just kernel-binary libs/Accel/demos/threshold.xtl --out threshold.bin
kernel-binary FILE *args: build
    shift; XETAL_PATH="$(scripts/libs.py path)" target/release/xetal-gpu binary {{FILE}} "$@"

# The OpenCL evidence for a demo (XIR, OpenCL C, plan, run vs baseline, program binary, environment) into DIR: just opencl-evidence docs/evidence/m1max-opencl-20261021
opencl-evidence DIR *args: build
    shift; scripts/opencl-evidence.sh {{DIR}} "$@"

# Does the Mojo runtime survive many threads? Processes that crashed, and what was running: just mojo-stress --serialize none --calls run
mojo-stress *args:
    cd components && cargo run -q -p xetal-gpu-mojo --bin xetal-mojo-stress -- "$@"

# Catch a Mojo runtime crash under lldb: the crashed thread's backtrace and the calls running (all threads: work/mojo-crash.txt)
mojo-crash *args:
    scripts/mojo-crash.sh "$@"

# The Mojo source the Mojo backend builds for a program
mojo-kernel FILE: build
    XETAL_PATH="$(scripts/libs.py path)" target/release/xetal-gpu kernel {{FILE}} --backend mojo

# Pin a committed ref of ../X_eTaL-ML (default HEAD) in XETAL_ML_COMMIT; commit it on its own after just ml-bench
ml-pin ref="HEAD":
    scripts/xetal-ml.sh --pin "$1"

# X_eTaL-ML's workloads from source on the evaluator, the interpreter, every device and through the macro, timed: docs/ml-results.md
ml-bench *args:
    scripts/ml-bench.py "$@"

# Check benchmark reporting and refusal to skip a required GPU
test-ml-bench:
    python3 scripts/selftest-ml-bench.py

# Convert text weights to checked binary arrays; shape is 2,3 or scalar
pack-array scalar shape input output:
    target/release/xetal-gpu pack "$1" "$2" "$3" "$4"

# Prepare the pinned model and compare binary file binding with the text bridge
binary-bench *args:
    python3 scripts/bench-binary.py "$@"

# Set up an isolated OpenBLAS CPU baseline for repeated inference timing
session-setup:
    uv venv --python python3 work/session-python
    uv pip install --python work/session-python/bin/python numpy==2.5.4 threadpoolctl==3.7.0

# Repeated inference with resident weights; CPU OpenBLAS and GPU batch sweep
session-bench *args:
    work/session-python/bin/python scripts/bench-session.py "$@"

# Check every demo, lowered from its source, on the devices with a schedule file and Float tolerance
check-schedule file tolerance="1e-5":
    scripts/check-equiv.sh "$1" "$2"

# The offload demo: a 512 by 512 product and a million elementwise items, evaluator against GPU through the extension, timed (about 40 s)
offload:
    @scripts/xx run extensions/gpu/demos/offload.xtl

# Run a program with xetal-x, the gpu extension and this repository's libraries: just run-x prog.xtl
run-x file:
    @scripts/xx run "$1"

# Check the pinned xetal-x: it reports its commit, hello answers through the bridge, every library program gives its baseline under its X_eTaL
check-xetal-x:
    scripts/check-xetal-x.sh

# Check the pinned X_eTaL: CLI builds, answers, reports its commit, dumps Core
check-xetal:
    scripts/check-xetal.sh

# The libraries: name, recommended alias, what it is
libs:
    @scripts/libs.py table | column -t -s "$(printf '\t')"

# The directories to put on XETAL_PATH: export XETAL_PATH="$(just path)"
path:
    @scripts/libs.py path

# Start a library from templates/Library: just new-lib Accel ac: "the acceleratable subset"
new-lib name alias summary:
    scripts/new-lib.sh "$1" "$2" "$3"

# Run a library's test programs (or one): just run-lib Accel basics
run-lib name prog="":
    @scripts/run-lib.sh "$1" ${2:+"$2"}

# Run a library's demos (or one): just demo-lib Accel vector-add
demo-lib name prog="":
    @scripts/run-lib.sh --demos "$1" ${2:+"$2"}

# A library's demo as a notebook, each statement then its output
show-lib name prog="":
    @scripts/run-lib.sh --echo --demos "$1" ${2:+"$2"}

# A library's exported names and their types: just types Accel
types name:
    @for f in libs/$1/src/$1.xtl libs/$1/src/$1.xtlm; do [ -f "$f" ] && scripts/xt type "$f"; done; true

# Test one library with reg-rs: pinned types, test programs, demos
test-lib name:
    scripts/test-libs.sh "$1"

# Create missing baselines and accept new output for one library (review the diff!)
bless-lib name:
    XETAL_BLESS=1 scripts/test-libs.sh "$1"

# Test everything: every library's baselines, the Rust components, the equivalence checks
test:
    scripts/test-libs.sh
    @[ -f components/Cargo.toml ] && (cd components && cargo test -q) || true
    @[ -x scripts/check-equiv.sh ] && scripts/check-equiv.sh || true

# The reductions and the pipeline at large sizes (default 1024 65536 1048576), evaluator against interpreter and GPU, timed: just sizes
sizes *n:
    scripts/check-sizes.py --table "$@"

# Run every library's ## >> examples (xetal doc --test)
doc-test:
    scripts/doc-test.sh

# Lint every X_eTaL file (libraries, tests, demos, the gpu facade) with the pinned xetal's linter; a warning fails
lint:
    scripts/lint-libs.sh

# Build the live site into pages/ (not tracked): the docs (pages/doc) and the landing page
pages:
    scripts/build-pages.sh

# Publish the site: build pages/ from this commit and make it the gh-pages branch's only commit (needs a clean work tree)
publish:
    scripts/publish-pages.sh

# Check the published site: the landing page names this commit, the doc pages show the doc comments
check-live:
    scripts/check-live.sh

# The XIR program an X_eTaL program lowers to: just lower libs/Accel/demos/tiny-net.xtl
lower file:
    @cd components && cargo build -q --release -p xetal-gpu-cli && cd .. && XETAL_PATH="$(scripts/libs.py path)" target/release/xetal-gpu lower "$1"

# Build the GPU tool, xetal-gpu (components/cli), in release mode
build:
    cd components && cargo build -q --release -p xetal-gpu-cli

# The full pre-commit gate: pinned X_eTaL, tooling self-tests, baselines, components, equivalence, spelling, markdown
gate:
    scripts/gate.sh

# Show the agentrail saga state and the current step
status:
    agentrail status

# Open the saga plan
plan:
    @cat docs/plan.md

# Report allocation reuse and launch/guard costs without allocating GPU memory.
ray-memory file="work/ray-integration/diagnostic-source.xir": build
    target/release/xetal-gpu memory "{{file}}"

# Render a native high-resolution CPU still using an isolated committed snapshot.
ray-hires-cpu *args:
    python3 scripts/ray-render-cpu-tiles.py {{args}}

# Curate the completed native still for the gallery.
ray-stage-still:
    python3 scripts/stage-ray-still.py

# Validate camera/sample coordinates across independently rendered strips.
ray-test-cpu-tiles:
    python3 scripts/test-ray-cpu-tiles.py

# Validate the curated high-resolution still and its uncompressed masters.
ray-test-still:
    python3 scripts/test-ray-still.py

# Experimental shared ray tracing through structured OpenCL regions
ray-render-regions *args:
    python3 scripts/ray-render-regions.py {{args}}

# Generic region, shared ray-query and shading CPU/GPU checks
ray-test-regions:
    cd components && cargo test -p xetal-gpu-cli --test regions -- --nocapture

# Curate a completed native glass still with raw Float and matched-source evidence
ray-stage-glass *args:
    python3 scripts/stage-glass-still.py {{args}}

# Verify the curated glass still and uncompressed masters
ray-test-glass-still:
    python3 scripts/test-glass-still.py

# Shared dielectric optics, medium transitions and GPU refusal/recovery checks
ray-test-glass:
    cd components && cargo test -p xetal-gpu-cli --test glass -- --nocapture

# Render both backends from identical source and retain paired TIFF/Float output
ray-image-pair *args:
    python3 scripts/ray-render-regions.py --width 16 --height 8 --compare-cpu --output work/ray-pair/logo {{args}}

# Freeze a completed pair with exact source, Float data and uncompressed masters
ray-stage-pair *args:
    python3 scripts/stage-ray-pair.py {{args}}

# Independent CPU/GPU Float and TIFF pixel/tag checks on curated evidence
ray-test-pair:
    python3 scripts/test-ray-pair.py

# Trace the periodic pipe corridor in resident multi-frame GPU batches
ray-pipe-render *args:
    python3 scripts/ray-pipe-flythrough.py {{args}}

# Compare decoded animation formats and curate every uncompressed frame
ray-pipe-media *args:
    python3 scripts/ray-pipe-media.py {{args}}

# Check native frame masters, the GPU-rendered loop seam and encoded playback
ray-test-pipes:
    python3 scripts/test-pipe-media.py

# Validate visible source links and recording-specific library references in built pages
ray-test-sources:
    python3 scripts/test-ray-sources.py

# Render the Cornell benchmark on CPU and GPU and compare against the committed pbrt reference
ray-cornell *args:
    python3 scripts/ray-cornell.py {{args}}

# The same renders and comparisons, then stage site-assets/ray/cornell
ray-cornell-stage *args:
    python3 scripts/ray-cornell.py --stage {{args}}

# Re-derive the matched-transport pbrt reference scene (add --render with a pbrt build in work/pbrt-v4)
ray-cornell-reference *args:
    python3 scripts/cornell-reference.py {{args}}

# Validate the committed Cornell benchmark entry (no device or pbrt needed)
ray-test-cornell:
    python3 scripts/test-cornell.py

# Benchmark the logo ray tracer: correctness-checked CPU/GPU resolution sweep with medians (docs/rtx5060-ray-bench.md)
ray-bench-run *args:
    python3 scripts/ray-bench.py {{args}}

# Verify the committed ray benchmark report against its JSON evidence
ray-bench-check:
    python3 scripts/ray-bench.py --check

# The never-deferred checks: no build warning and clippy -D warnings, every Cargo workspace or those under the directories named (docs/toolchain.md)
warnings *dirs:
    scripts/check-warnings.sh {{dirs}}

# After rustup update: move rust-toolchain.toml to the new stable (or VERSION) and run the warning check
toolchain-bump *version:
    scripts/toolchain-bump.sh {{version}}
