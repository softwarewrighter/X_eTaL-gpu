# The Rust toolchain

This repository's Rust is built and checked with one Rust version,
named in `rust-toolchain.toml` at its root. rustup reads that file in
every directory below it, so `cargo` in any workspace here uses that
version whatever your default is, and every machine and agent sees
the same warnings. The file also asks for `rustfmt`, `clippy` and the
`wasm32-unknown-unknown` target (pages that run in the browser).
Once, in a new clone, install it (with no name, rustup installs the
version the file gives, with its components and target):

```bash
rustup toolchain install
```

Without that, rustup still installs it the first time `cargo` runs,
but warns that this automatic install is deprecated.

Without the file, a newer `cargo` on one machine can report warnings
that an older one elsewhere never shows (Rust 1.97 added the unused
dependency warnings that way). X_eTaL itself pins its toolchain the
same way, so a pinned X_eTaL clone under `work/` builds with the
version its own commit names, or with this one before X_eTaL had the
file.

## Checking for warnings

Before any commit or push, a build and clippy with no warning at all
(CLAUDE.md):

```bash
just warnings                 # every Cargo workspace in the repository
just warnings site demos/x    # only the workspaces under these directories
```

It finds the workspaces from the `Cargo.toml` files outside `work/`,
`target/`, `third_party/` and `pages/`, runs `cargo build
--all-targets` and `cargo clippy --all-targets --all-features -- -D
warnings` in each (and clippy for wasm32 where a `Trunk.toml` or
`index.html` sits beside the manifest), prints each warning with its
workspace, and fails if there is one. A warning is fixed, never
silenced with `#[allow]`. A workspace that cannot be built here (a
template) is named, with the reason, in `scripts/check-warnings.skip`.

## After `rustup update`

`rustup update` installs a newer stable, but this repository keeps
building with the pinned version until the file moves. To move it:

```bash
rustup update
just toolchain-bump            # to the stable rustup just installed
just toolchain-bump 1.101.0    # or to a version you name
```

`toolchain-bump` writes the new version into `rust-toolchain.toml`,
installs it with the components and target, and runs `just warnings`.

- If it reports no warnings, commit `rust-toolchain.toml` alone, with
  a `build` line in `CHANGES.md` naming the old and new versions.
- If the new Rust brings warnings, fix them before anything else and
  commit the fixes together with `rust-toolchain.toml`, so no commit
  ever builds with warnings. Run the tests of what you changed.

Do this when convenient, not mid-step: a new Rust changes no behavior
here, only what the compiler and clippy say. Moving X_eTaL's own
toolchain first and then each sibling keeps them on one version.

## Checking which Rust is in use

```bash
rustup show active-toolchain   # the version this directory uses, and why
rustc --version
```
