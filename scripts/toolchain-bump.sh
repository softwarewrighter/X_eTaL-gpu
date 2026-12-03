#!/usr/bin/env bash
# Move rust-toolchain.toml to a newer Rust (docs/toolchain.md), then
# run the warning check with it. The version defaults to what
# `rustup update` installed as stable.
#   scripts/toolchain-bump.sh           # the installed stable
#   scripts/toolchain-bump.sh 1.101.0   # a given version
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
file="$root/rust-toolchain.toml"
old=$(sed -n 's/^channel = "\(.*\)"/\1/p' "$file")
new="${1:-$(rustup run stable rustc --version | awk '{print $2}')}"
if [ "$new" = "$old" ]; then
    echo "toolchain-bump: already at $old"
    exit 0
fi
sed -i.bak "s/^channel = \".*\"/channel = \"$new\"/" "$file" && rm -f "$file.bak"
echo "toolchain-bump: $old -> $new"
(cd "$root" && rustup toolchain install)
if "$root/scripts/check-warnings.sh"; then
    echo "toolchain-bump: clean at $new; commit rust-toolchain.toml with a CHANGES line (build)"
else
    echo "toolchain-bump: $new brings warnings: fix them, in the same commit as rust-toolchain.toml, before any other work" >&2
    exit 1
fi
