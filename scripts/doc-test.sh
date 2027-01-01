#!/usr/bin/env bash
# Run every library's ## >> examples (xetal doc --test): this
# repository's libraries with the pinned xetal (scripts/xt), the gpu
# extension's facade with xetal-x (scripts/xx). An example whose
# output differs from the ## lines under it fails. The accelerate
# macro's examples (Gpu.xtlm) run on an OpenCL device: without one they
# are skipped, and the script says so (as scripts/test-ext.sh does).
#   scripts/doc-test.sh
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"
fail=0
for f in libs/*/src/*.xtl; do
  out="$(scripts/xt doc --test "$f" 2>&1)" || { echo "$out"; fail=1; }
  echo "$out" | tail -1 | sed "s#^#$f: #"
done
has_device=1
"$root/target/release/xetal-gpu" devices 2>/dev/null | grep -q '^opencl:' || has_device=0
for f in extensions/gpu/lib/Gpu.xtl extensions/gpu/lib/Gpu.xtlm; do
  if [ "$has_device" = 0 ] && [ "$f" = extensions/gpu/lib/Gpu.xtlm ]; then
    echo "skipped: $f doc examples (no OpenCL device)"; continue
  fi
  out="$(scripts/xx doc --test "$f" 2>&1)" || { echo "$out"; fail=1; }
  echo "$out" | tail -1 | sed "s#^#$f: #"
done
exit $fail
