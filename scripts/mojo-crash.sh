#!/usr/bin/env bash
# Catch a crash of Mojo's runtime in a debugger: runs xetal-mojo-stress
# in one process under lldb, again until it crashes (or TRIES, 20, runs
# did not), then prints the crashed thread's backtrace and the calls that
# were running. Every thread's is in work/mojo-crash.txt. Options are xetal-mojo-stress's; with
# none, no call is serialized, which is the race itself.
#   scripts/mojo-crash.sh
#   scripts/mojo-crash.sh --serialize all --threads 16
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"
command -v lldb >/dev/null || { echo "lldb is required (macOS: xcode-select --install; Linux: the lldb package)" >&2; exit 1; }
bin/mojo --version >/dev/null 2>&1 || { echo "no Mojo compiler (just mojo installs it)" >&2; exit 1; }
[ $# -gt 0 ] || set -- --serialize none
serialize=all; previous=
for a in "$@"; do [ "$previous" = --serialize ] && serialize="$a"; previous="$a"; done
(cd components && cargo build -q -p xetal-gpu-mojo --bins)
out=work/mojo-crash.txt
for try in $(seq "${TRIES:-20}"); do
  XETAL_GPU_MOJO_TRACE=1 XETAL_GPU_MOJO_SERIALIZE="$serialize" \
    lldb --batch -o run -k "thread backtrace" -k "script print('every thread:')" -k "thread backtrace all" -k quit -- target/debug/xetal-mojo-stress --child "$@" >"$out" 2>&1 || true
  if grep -q "stop reason" "$out"; then
    echo "crashed on try $try:"
    sed -n '/(lldb) thread backtrace$/,/every thread:/p' "$out" | grep -E "stop reason|frame #" | sed 's/0x[0-9a-f]\{16\} //' | cut -c1-150 | head -25
    echo "calls running:"
    awk '/^mojo-trace/ { k = $4 " " $6 " " $7; if ($5 == ">") r[k] = 1; else delete r[k] } END { for (k in r) print "  " k }' "$out" | sort
    echo "every thread, with the trace: $out"
    exit 0
  fi
done
echo "no crash in ${TRIES:-20} tries (last session: $out)"
