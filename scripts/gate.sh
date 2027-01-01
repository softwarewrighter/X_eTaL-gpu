#!/usr/bin/env bash
# The pre-commit gate: the pinned X_eTaL (scripts/check-xetal.sh; it
# clones and builds on a fresh checkout), the pinned xetal-x of
# X_eTaL-extensions (scripts/check-xetal-x.sh), the library tooling's
# self-test, every library's baselines, the Rust components (format,
# clippy, tests), the equivalence checks (CPU evaluator against the
# XIR interpreter and, when a device is present, the GPU; the
# reductions at sizes beyond one work-group), American
# spellings, then ASCII-only markdown for the docs we own.
#   scripts/gate.sh
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"
"$root/scripts/check-xetal.sh"
"$root/scripts/check-xetal-x.sh"
"$root/scripts/gpu-ext.sh" --check
"$root/scripts/test-ext.sh"
"$root/scripts/selftest-libs.sh"
"$root/scripts/test-libs.sh"
python3 "$root/scripts/test-ray-image.py"
python3 "$root/scripts/test-ray-scene.py"
python3 "$root/scripts/test-glass-scene.py"
python3 "$root/scripts/test-ray-media.py"
python3 "$root/scripts/test-ray-cpu-tiles.py"
python3 "$root/scripts/test-ray-still.py"
python3 "$root/scripts/test-ray-gpu-still.py"
python3 "$root/scripts/test-ray-pair.py"
python3 "$root/scripts/test-glass-still.py"
python3 "$root/scripts/test-pipe-media.py"
python3 "$root/scripts/test-cornell.py"
python3 "$root/scripts/ray-bench.py" --check
"$root/scripts/ray-check-cpu.sh"
if [ -f "$root/components/Cargo.toml" ]; then
  (cd "$root/components" && cargo fmt --all --check) || { echo "FAIL: cargo fmt (run: cd components && cargo fmt --all)"; exit 1; }
  (cd "$root/components" && cargo clippy -q --all-targets -- -D warnings) || { echo "FAIL: cargo clippy"; exit 1; }
  (cd "$root/components" && cargo test -q >/dev/null 2>&1) || { (cd "$root/components" && cargo test); echo "FAIL: cargo test"; exit 1; }
  echo "ok: components (fmt, clippy, tests)"
fi
"$root/scripts/check-equiv.sh" || { echo "FAIL: check-equiv"; exit 1; }
# The libraries' ## >> examples, the linter, and the site built (docs and landing page).
"$root/scripts/doc-test.sh"
"$root/scripts/lint-libs.sh"
"$root/scripts/build-pages.sh" >/dev/null
python3 "$root/scripts/test-ray-sources.py"
echo "ok: pages (built)"
# The reductions beyond one work-group and a 64 by 64 product (the
# larger sizes are `just sizes`).
"$root/scripts/check-sizes.py" 1024 65536 m64 || { echo "FAIL: check-sizes"; exit 1; }
# X_eTaL-ML's benchmarks agree with the evaluator (the timed table is `just ml-bench`).
# The Mojo toolchain, if installed (the Mojo backend's device tests run in the components' tests when it is).
"$root/scripts/mojo.sh" --check || true
python3 "$root/scripts/selftest-ml-bench.py"
"$root/scripts/ml-bench.py" --check
python3 "$root/scripts/bench-binary.py" --check
python3 "$root/scripts/bench-session.py" --check
# American spellings only (the checker checks itself first).
"$root/scripts/check-spelling.py" --self-test
"$root/scripts/check-spelling.py"
md=(README.md CHANGES.md docs/pipe-flythrough.md docs/ray-sources.md docs/ray-performance.md docs/ray-integration.md docs/ray-tracing-plan.md docs/glass-scene-plan.md docs/cornell-benchmark.md docs/xetal-libraries-ask.md docs/plan.md docs/xetal-asks.md docs/macros-and-extensions.md docs/tuple-plan.md docs/binary-arrays.md docs/gpu-sessions.md docs/ml-results.md docs/arch-rerun.md extensions/gpu/README.md components/mojo/README.md ml/README.md)
# Includes the RTX Mojo report, docs/rtx5060-mojo-results.md.
for f in docs/rtx5060-*.md docs/m1max-*.md docs/linux-*.md docs/gpu-sessions.md; do [ -e "$f" ] && md+=("$f"); done
for f in libs/*/README.md libs/*/docs/README.md components/*/README.md; do [ -e "$f" ] && md+=("$f"); done
for f in "${md[@]}"; do sw-markdown-checker -f "$f" >/dev/null || { sw-markdown-checker -f "$f"; exit 1; }; done
echo "gate: ok"
