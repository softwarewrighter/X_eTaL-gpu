# xetal-gpu-lower

The lowering: X_eTaL source to an XIR program, through the pinned
X_eTaL's own crates. `xetal_program::load` assembles a program with
its libraries (found beside it and on `XETAL_PATH`) and lowers it to
X_eTaL's Core; this crate walks that Core and builds the XIR program
the device runs. Nothing is parsed here, and no library body is
copied: the same Core the evaluator runs is what gets translated.

```
xetal-gpu lower libs/Accel/demos/tiny-net.xtl    # the XIR program
xetal-gpu run libs/Accel/demos/tiny-net.xtl --device opencl:0
xetal-gpu explain libs/Accel/demos/tiny-net.xtl  # which X_eTaL became which kernels
```

Every `xetal-gpu` command takes an `.xtl` file as well as an `.xir`
one; the `.xtl` is lowered first. The crate depends by path on the
clone in `work/xetal` (`just xetal` makes it), so a fresh checkout
builds the components only after that; the pin is `XETAL_COMMIT`, and
what a repin breaks here is fixed here (ask G11 in
`docs/xetal-asks.md`).

## Repeated expression work

The builder uses XIR's incremental checker for each new value rather
than cloning and rechecking the entire prefix. Identical immutable SSA
expressions reuse their original value, including guards with the same
condition and message. Different inputs and different failure messages
remain distinct; the first guard stays in its original execution order.
Rollback removes entries for discarded values. This does not evaluate
renderer outputs on the host or remove validation of changed inputs.

The ray-tracing input tests bind and change geometry, origins, directions
and materials through actual library entry points, compare GPU pixels,
check invalid data, and recover in the same prepared session. See
[performance choices](../../docs/ray-performance.md) for measured graph
sizes and remaining primitive-loop expansion costs.

## How it translates

The translator is a small evaluator over Core. A value is one of:

- **static**: known now. A literal, a strand, a file read with
  `[]N_GET` and `n_umbers`, a shape (`s_hape`, `t_ally`, `f_irst`,
  `c_at` of shapes), a count, a range. A static value is also marked
  *shape-like* (a shape, a count, Int arithmetic on those) or *data*
  (a strand, a range, a reshape, a file).
- **a node**: a value of the XIR program being built, which the device
  computes.
- a function (a library or local lambda with its environment), a
  primitive with the functions it has taken (`'+ r_/` is `r_/`
  holding `+`), a primitive waiting for its right argument, `p_ower`
  waiting for its count, text, unit, a tuple.

A primitive applied to arguments:

- folds, when every argument is static and shape-like and the
  primitive is Int arithmetic, a take or drop, or a select of shapes
  (so `f_irst -1 t_ake s_hape m` and `(2 s_elect s_hape x) - 2` are
  numbers the program never sees);
- builds data statically when it is a constructor (`r_eshape` of a
  strand, `r_ange`, `o_ffsets`, `f_loat` of a static, `n_umbers`), so
  a program's weights and batch become constants written in once,
  under the name the program gave them;
- builds a long range on the device: a static vector of 4096 or more
  consecutive Ints (`r_ange n`, `o_ffsets n`) that must become a value
  of the program is not written out. It is the table of sums of two
  constants of about sqrt(n) items each, raveled (and cut to n when n
  is not their product), so `i := (r_ange 1000000) - 1` is 11 KB of
  XIR text rather than 7 MB, and a 1080p frame's pixel index two
  constants of 1440 items. A range used only for its shape or as a
  count, and any shorter one, stays static (`tests/range.rs`);
- emits an XIR operation otherwise, its static arguments written in
  as constants: arithmetic and comparisons with scalar extension (a
  literal adapts to the type it meets, so `x m_ax 0` on Floats is
  `max` with `0.0`; `/` gives a Float, so Ints are made Floats
  first; `^` is `pow` on Floats, Ints made Floats first, so `(x) ^ 0.5`
  and `x ^ y` both lower; `d_iv` and `m_od` are for Ints), typed Bool
  `n_ot`, `&`, `|`, `e_xp`, `l_og`, `s_qrt`, `s_in`, `c_os`, `n_eg`,
  `a_bs`, `f_loat`, `f_loor`, `r_/`
  with and without an axis (all axes is the whole), Bool all/any reductions
  with empty identities, whole-array `m_atch`, `'+ '* i_nner`,
  `t_able` with `l_eft`, `r_ight`, an arithmetic function or a
  comparison (`'= t_able`), `t_ake`
  and `d_rop` along any axis, `r_avel`, `r_eshape`, `o_-`, `o_\`
  and `o_\_jk`, `t_ranspose`, `s_elect` along any axis, `c_at` and
  `c_at_k` of device arrays.

Shape comparisons/boolean metadata fold so shape guards decide during
lowering; a failing static panic retains its message. m_atch compares
equal-type arrays (Bool/Int normalization is supported) and static strings;
Float/Int cross-type matching remains outside the subset.

Boolean maps and all/any reductions accept Bool or numeric 0/1 arrays.
Numeric inputs are checked before conversion; other values fail at runtime.

A library function is a closure inlined at each call; `let` and
`eval` statements run in order, every `eval` an output. `p_ower` with
a static count unrolls. What is outside the subset is refused with a
reason naming the X_eTaL construct: a general dynamic branch, a
variable that changes, `w_here` (a shape the data decides), `s_\`,
`g_rade`, `s_ort`, `u_nique`, `r_eplicate`, `i_ndexOf`, `m_ap`,
`t_anh`, `m_od` of Floats, a reshape whose shape the device computes,
a tuple as a function's result, `i_nner` with other functions than `+`
and `*`. `components/lower/tests/subset.rs` lowers one example of each
construct named in this section and the one before, so the two lists
are the translator's: change them together.

## What the device cannot take, the evaluator computes

A top-level statement that is refused does not fail the program
(`lower_file_full`, what `xetal-gpu run` uses): the pinned `xetal`
runs the program up to that statement, in the program's directory
with its libraries, and

- for a binding (`v := s_ort ...`), prints the value's shape and
  items, which come back as an **input** of the XIR program under the
  binding's name, bound with the program; the device computes
  everything that follows from it;
- for a printed statement (`w_here v > 4`), prints it, and that text
  is printed in its place among the device's outputs
  (`Lowered::printed` is the order).

So data preparation stays X_eTaL, however it is written, and the
accelerated part is whatever the subset covers. The attempt's partial
values are rolled back first, so nothing dead reaches a kernel. Each
evaluator run goes through a temporary file beside the program
(`.xetal-gpu-host-PID.xtl`, removed after); `xetal` is `bin/xetal`
of the repository containing the program or the working directory,
or `XETAL_BIN`. The cost is one evaluator run per such statement
(two for a printed one), fine for a demo, to be replaced by the
session's binary binding when a model's batch is large.

`xetal-gpu explain FILE.xtl` ends with a `from:` section naming,
for each kernel, the X_eTaL lines whose values it computes.

## Cached

Lowering a program with host-evaluated statements costs an evaluator
run per statement (the world model: 41 s), so a lowering is kept
(`cache.rs`) under `work/lower-cache/` of the repository holding the
tool (or `XETAL_GPU_CACHE`; `XETAL_GPU_NO_CACHE=1` turns it off):
the XIR text, the evaluator-made inputs as `.xta`, the printed order,
the lines and the reasons, keyed by a hash of everything the lowering
read (the program and its libraries as one text, the files `[]N_GET`
read) and of the tool's executable (its size and modification time,
so a rebuild invalidates). The world model lowers in 0.15 s from the
cache.

## A function for the runner

`lower_function(text, params, dir, uses)` lowers one function given
as its source (`{ x w -> ... }`) for arguments of the given types:
the function is defined as `u:a_ccel` in a program of its own with
the imports `uses` (the calling file's `u_se<` lines; its libraries
are found in `dir`, then on `XETAL_PATH`), applied to one
input per parameter, and its result is the program's output. This is
what the gpu extension runs for `gp:a_ccel<`: the arguments' shapes
are known when they are bound, so the lowering is specialized to
them and cached by the runner per set of types.

## A function a program defines

`lower_function_in(source, function, params, regions)` lowers a
function of a program file where it stands. A `Source` is the `file`
the text is from, the `text`, and the `libraries` to search:

```rust
let source = Source {
    file: path,                             // imports are found beside it first
    text: &text,                            // the whole program, as written
    libraries: &FsLibraries::from_env(),    // then here (XETAL_PATH)
};
let lowered = lower_function_in(&source, "u:l_ambert", &params, true)?;
```

`function` is the name of a function the program defines (`u:`, `h:`)
or a lambda using its names. The function reaches the program's other
definitions, the libraries beside the file and the macros stored with
them (`.xtlm`), and the top-level values it uses, its libraries'
private ones included. The program gets one input per parameter, in
order and before every other value, under the parameter's name. What
the program prints and the values the function does not use are left
out. A value it uses that is outside the subset is an error naming
the value: nothing here is handed to the evaluator. `file` is not
read, so the text may be an editor's, and `libraries` may be any
`Libraries` (it must be `Sync`, as `regions` lowers on a thread), such
as ones held in a browser. A library file (`l:` names) is not a
program: import it and name its export.

## Checked

`components/lower/tests/demos.rs` lowers every demo in
`libs/*/demos/` and runs it on the reference interpreter: the output
must be the evaluator's baseline, exactly. `scripts/check-equiv.sh`
(in the gate) does the same through `xetal-gpu run`, on the
interpreter and on every device found (Floats within 1e-5), and
`components/opencl/tests/twins.rs` pins each lowered program's
kernel source and plan. The twelve hand-written twins were this
translator's oracle until it passed all of them (2026-10-13); ten of
the twelve lowered programs plan launch for launch as the hand twins
did, and the other two differ because the source recomputes a value
the twin shared, or spells top-k as its composition.

## Not yet

`s_\`; `w_here`; `g_rade`, `s_ort`, `u_nique`, `r_eplicate` and
`i_ndexOf`; `t_anh`; tuples as several inputs and outputs;
`m_ap` over rows; `e_ach` over a vector the device computes (a loop
over calls, as the tiny GPT's batch has it, stays on the evaluator).
A statement inside a function that is outside the subset still fails
the whole function (only top-level statements fall back to the
evaluator). A reshape whose shape comes from data (not from a
shape) is refused: shapes are folded statically, data is not.

Scalar Bool guards whose failure branch is a static-message panic lower
to ordered runtime checks; general dynamic branches remain refused.
Numeric 0/1 boolean inputs are validated before conversion, including
all/any reductions. f_irst removes its selected axis (default 1), so a
vector returns a scalar and f_irst_2 of a matrix returns its first column.
Empty axes return the evaluator prototype rather than an invalid take.

## Opt-in structured lowering

The lower_source_regions and lower_function_regions APIs enable retained
fixed-shape p_ower bodies, scalar e_ach over device vectors, and mapped
cells: `m_ix 'f m_ap v` traces the map once as a region whose lanes each
write their item's fixed-shape cell, stacked on a new leading axis, so the
boxed intermediate never exists on the device and only m_ix may consume
m_ap's result. The CLI selects this with --regions. Ordinary lowering
remains compatible with the existing OpenCL/Mojo baselines. A symbolic
state traces the body once; external values become captures, with total
invariant calculations hoisted while guards and potentially failing
operations retain their order.
The GPU-specific per-pixel adapter is examples/ray/region-shade.xtl (its
first version returned scalar channels and traced each pixel three times);
all ray math remains in the shared general libraries. See
docs/ray-performance.md for the tested scope and remaining optimizations.


With --regions, dynamic scalar branches preserve lazy evaluation through
predicated operations and recursively merged tuple components. Bounded
positions support count and first-match queries, including the evaluator's
zero prototype for an empty first. General dynamic-size arrays remain
unsupported. Membership lowers to ordinary comparison/reduction operations.
Device-dependent scalar repeat counts stay device loops with negative-count
validation. Tuple recurrence still expands linearly in a static cap.

Immutable closed validations may fall back to the pinned evaluator after
ordinary lowering refuses them. This requires pure expressions, no bound
inputs or effects, and at most one million evaluator transitions. Immutable
SSA dependencies are checked before evaluating; guarded operations and
regions are ineligible. Empty primitive results require a known scalar type.
This validates static geometry without replacing device ray calculations
with a host-rendered image. Glass uses the same shared implementation as
CPU; see docs/glass-scene-plan.md for evidence and remaining limits.
