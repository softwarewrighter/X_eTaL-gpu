#!/usr/bin/env bash
# The two checks never deferred before a commit or push (CLAUDE.md):
# in every Cargo workspace of this repository (or those named), a
# `cargo build --all-targets` with no warning and `cargo clippy
# --all-targets --all-features -- -D warnings`; a workspace with a
# Trunk.toml or index.html beside its manifest (a browser page) also
# gets clippy for wasm32. Workspaces are found from the Cargo.toml
# files outside work/, target/, third_party/, pages/ and node_modules/;
# a path in scripts/check-warnings.skip (one per line, a reason after
# #) is left out. Prints each warning with its workspace and fails if
# there is one.
#   scripts/check-warnings.sh               # every workspace
#   scripts/check-warnings.sh site demos/x  # these directories
set -uo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root" || exit 1
skip=()
if [ -f scripts/check-warnings.skip ]; then
    while read -r line; do
        line="${line%%#*}"; line="${line// /}"
        [ -n "$line" ] && skip+=("$line")
    done < scripts/check-warnings.skip
fi
workspaces() {
    find "${@:-.}" -name Cargo.toml \
        -not -path '*/work/*' -not -path '*/target/*' -not -path '*/third_party/*' \
        -not -path '*/pages/*' -not -path '*/node_modules/*' -not -path '*/.git/*' |
    while read -r m; do
        cargo locate-project --workspace --message-format plain --manifest-path "$m" 2>/dev/null ||
            echo "UNREADABLE:$m"
    done | sed "s|^$root/||; s|^\./||" | sort -u
}
skipped() {
    local w; for w in ${skip[@]+"${skip[@]}"}; do [[ "$1" == "$w"* ]] && return 0; done; return 1
}
found=0
report() { # workspace, label, cargo output
    local hits
    hits=$(grep -E '^(warning|error)' <<<"$3" | grep -v '^error: could not compile')
    if [ -n "$hits" ]; then
        sed "s|^|$1 $2: |" <<<"$hits"
        found=1
    fi
}
for m in $(workspaces "$@"); do
    if [[ "$m" == UNREADABLE:* ]]; then
        echo "${m#UNREADABLE:}: cargo cannot read this manifest"; found=1; continue
    fi
    dir=$(dirname "$m")
    skipped "$dir" && { echo "==> $dir (skipped, scripts/check-warnings.skip)"; continue; }
    echo "==> $dir"
    pushd "$dir" >/dev/null || exit 1
    report "$dir" build "$(cargo build --all-targets 2>&1)"
    report "$dir" clippy "$(cargo clippy --all-targets --all-features -- -D warnings 2>&1)"
    if [ -f Trunk.toml ] || [ -f index.html ]; then
        report "$dir" wasm32 "$(cargo clippy --target wasm32-unknown-unknown --all-features -- -D warnings 2>&1)"
    fi
    popd >/dev/null || exit 1
done
if [ "$found" -ne 0 ]; then
    echo "check-warnings: warnings found; fix them (never #[allow]) before committing" >&2
    exit 1
fi
echo "check-warnings: no warnings ($(rustc --version))"
