//! Type and shape checking: every value gets a type, or the program
//! is refused with a message naming the value.
//!
//! Rules (X_eTaL's, for the subset):
//! - a map's arguments have one scalar type, as its kind allows
//!   (`Num`: any number; `Float`: `/`, `exp`, `log` are Float only;
//!   `Int`: `idiv`, `mod`; comparisons give Bool; logic is Bool only);
//! - shapes agree exactly, except that a rank-0 argument extends
//!   to every item of the others (scalar extension);
//! - `select` takes a Bool condition and two values of one type;
//! - `reduce` folds a numeric array of rank 1 or more to rank 0;
//! - `cast` keeps the shape and changes the scalar type.

use crate::ir::*;
use crate::{err, Result};

/// A checked program: the program and the type of every value.
#[derive(Debug, Clone, PartialEq)]
pub struct Checked {
    pub program: Program,
    pub types: Vec<Ty>,
}

impl Checked {
    pub fn ty(&self, id: ValueId) -> &Ty {
        &self.types[id.0]
    }
}

/// Check a program; on success every value has its type.
pub fn check(program: Program) -> Result<Checked> {
    let mut types: Vec<Ty> = Vec::with_capacity(program.values.len());
    for (i, v) in program.values.iter().enumerate() {
        types.push(check_value(v, &types, &program.values[..i])?);
    }
    if program.outputs.iter().any(|id| id.0 >= types.len()) {
        return err("program output is not a defined value");
    }
    if program.outputs.is_empty() {
        return err("the program has no output");
    }
    Ok(Checked { program, types })
}

/// Check one SSA value against the already checked types of preceding values.
/// Incremental builders use the same rules as the whole-program checker.
pub fn check_value(v: &Value, types: &[Ty], preceding: &[Value]) -> Result<Ty> {
    if preceding.len() != types.len() {
        return err("preceding values and checked types must have the same length");
    }
    if v.op.args().iter().any(|id| id.0 >= types.len()) {
        return err(format!("%{}: operand does not precede this value", v.name));
    }
    let name = &v.name;
    let ty_of = |id: ValueId| -> &Ty { &types[id.0] };
    let ty = match &v.op {
        Op::Predicated { cond, op } => {
            if ty_of(*cond)
                != &(Ty {
                    scalar: Scalar::Bool,
                    shape: Shape::scalar(),
                })
            {
                return err(format!("%{name}: predicate must be a scalar Bool"));
            }
            if matches!(**op, Op::Input | Op::Const(_)) {
                return err("inputs/constants cannot be predicated");
            }
            check_value(
                &Value {
                    name: v.name.clone(),
                    ty: v.ty.clone(),
                    op: (**op).clone(),
                },
                types,
                preceding,
            )?
        }
        Op::Region { kind, args, body } => {
            if args.is_empty() {
                return err(format!("%{name}: region requires a state/item argument"));
            }
            for value in &body.values {
                let mut op = &value.op;
                while let Op::Predicated { op: inner, .. } = op {
                    op = inner;
                }
                if matches!(op, Op::Matmul { .. } | Op::TopK { .. }) {
                    return err(format!("%{name}: local region does not support {:?}", value.op));
                }
            }
            let inner = check((**body).clone())?;
            let ins = body.inputs();
            if ins.len() != args.len() || body.outputs.len() != 1 {
                return err(format!("%{name}: region inputs must match arguments and have one output"));
            }
            let mut first = ty_of(args[0]).clone();
            if *kind == RegionKind::Each {
                if first.shape.rank() != 1 {
                    return err(format!("%{name}: each requires a vector"));
                }
                first.shape = Shape::scalar();
            }
            for (i, (&input, &arg)) in ins.iter().zip(args).enumerate() {
                let expected = if i == 0 { &first } else { ty_of(arg) };
                if inner.ty(input) != expected {
                    return err(format!("%{name}: region input {i} must be {expected}"));
                }
            }
            if *kind == RegionKind::RepeatDynamic {
                let count = ty_of(*args.last().unwrap());
                if args.len() < 2 || !count.scalar.is_int() || !count.shape.is_scalar() {
                    return err("dynamic repeat requires a final scalar Int count");
                }
            }
            let result = inner.ty(body.outputs[0]);
            match kind {
                RegionKind::Repeat(_) | RegionKind::RepeatDynamic if result != &first => {
                    return err(format!("%{name}: repeated state must keep type {first}, got {result}"))
                }
                _ => {}
            }
            Ty {
                scalar: result.scalar,
                shape: match kind {
                    RegionKind::Once => result.shape.clone(),
                    // Each item's fixed-shape cell stacks on a new leading
                    // axis (m_ix over m_ap's boxes); a scalar body keeps
                    // the input vector's shape, as e_ach always had.
                    RegionKind::Each => {
                        let mut dims = vec![ty_of(args[0]).shape.len()];
                        dims.extend(result.shape.0.iter().copied());
                        Shape(dims)
                    }
                    _ => ty_of(args[0]).shape.clone(),
                },
            }
        }
        Op::Input => v.ty.clone().expect("an input declares its type"),
        Op::Const(c) => {
            let ty = v.ty.clone().expect("a const declares its type");
            let ok = match c {
                Const::Int(_) => ty.scalar.is_int(),
                Const::Float(_) => ty.scalar.is_float(),
                Const::Bool(_) => ty.scalar == Scalar::Bool,
            };
            if !ok {
                return err(format!("%{name}: the items do not fit {}", ty.scalar));
            }
            ty
        }
        Op::Map { op, args } => {
            let tys: Vec<&Ty> = args.iter().map(|a| ty_of(*a)).collect();
            let sc = tys[0].scalar;
            if let Some(t) = tys.iter().find(|t| t.scalar != sc) {
                return err(format!(
                    "%{name}: map {op} needs arguments of one scalar type, got {} and {}",
                    sc, t.scalar
                ));
            }
            let result = match op.kind() {
                MapKind::Num => {
                    require(name, op, sc.is_num(), sc, "a number")?;
                    sc
                }
                MapKind::Float => {
                    require(name, op, sc.is_float(), sc, "a Float (f32 or f64; cast an Int first)")?;
                    sc
                }
                MapKind::Int => {
                    require(name, op, sc.is_int(), sc, "an Int (i32 or i64)")?;
                    sc
                }
                MapKind::EqCompare => Scalar::Bool,
                MapKind::OrdCompare => {
                    require(name, op, sc.is_num(), sc, "a number")?;
                    Scalar::Bool
                }
                MapKind::Logic => {
                    require(name, op, sc == Scalar::Bool, sc, "a Bool")?;
                    Scalar::Bool
                }
            };
            let shape = extend(name, &format!("map {op}"), &tys.iter().map(|t| &t.shape).collect::<Vec<_>>())?;
            Ty { scalar: result, shape }
        }
        Op::Guard { cond, .. } => {
            let t = ty_of(*cond);
            if t.scalar != Scalar::Bool || !t.shape.is_scalar() {
                return err(format!("%{name}: guard requires a scalar Bool, got {t}"));
            }
            t.clone()
        }
        Op::Select { cond, a, b } => {
            let (tc, ta, tb) = (ty_of(*cond), ty_of(*a), ty_of(*b));
            if tc.scalar != Scalar::Bool {
                return err(format!("%{name}: select needs a Bool condition, got {}", tc.scalar));
            }
            if ta.scalar != tb.scalar {
                return err(format!(
                    "%{name}: select needs both values of one scalar type, got {} and {}",
                    ta.scalar, tb.scalar
                ));
            }
            let shape = extend(name, "select", &[&tc.shape, &ta.shape, &tb.shape])?;
            Ty { scalar: ta.scalar, shape }
        }
        Op::Reduce { op, arg, axis } => {
            let t = ty_of(*arg);
            if !t.scalar.is_num() {
                return err(format!("%{name}: reduce {op} needs numbers, got {}", t.scalar));
            }
            if t.shape.is_scalar() {
                return err(format!("%{name}: reduce {op} needs an array of rank 1 or more, got a single value"));
            }
            let shape = match axis {
                None if t.shape.is_empty() => return err(format!("%{name}: reduce {op} of an empty array has no value")),
                None => Shape::scalar(),
                Some(a) if *a > t.shape.rank() => {
                    return err(format!("%{name}: reduce {op} axis={a}: the array has rank {}", t.shape.rank()));
                }
                Some(a) => {
                    let mut dims = t.shape.0.clone();
                    if dims[a - 1] == 0 {
                        return err(format!("%{name}: reduce {op} axis={a}: that axis is empty, so there is no value"));
                    }
                    dims.remove(a - 1);
                    Shape(dims)
                }
            };
            Ty { scalar: t.scalar, shape }
        }
        Op::Matmul { a, b } => {
            let (ta, tb) = (ty_of(*a), ty_of(*b));
            if ta.scalar != tb.scalar || !ta.scalar.is_num() {
                return err(format!(
                    "%{name}: matmul needs numbers of one scalar type, got {} and {}",
                    ta.scalar, tb.scalar
                ));
            }
            if ta.shape.is_scalar() || tb.shape.is_scalar() {
                return err(format!(
                    "%{name}: matmul needs arrays of rank 1 or more (a single value scales: map mul)"
                ));
            }
            let n = *ta.shape.0.last().unwrap();
            if n != tb.shape.0[0] {
                return err(format!(
                    "%{name}: matmul: the last axis of {} ({n}) is not the first of {} ({})",
                    ta.shape, tb.shape, tb.shape.0[0]
                ));
            }
            if n == 0 {
                return err(format!("%{name}: matmul over an empty axis has no value"));
            }
            let mut dims = ta.shape.0[..ta.shape.rank() - 1].to_vec();
            dims.extend_from_slice(&tb.shape.0[1..]);
            Ty {
                scalar: ta.scalar,
                shape: Shape(dims),
            }
        }
        Op::Take { n, axis, arg } | Op::Drop { n, axis, arg } => {
            let t = ty_of(*arg);
            let what = if matches!(v.op, Op::Take { .. }) { "take" } else { "drop" };
            if t.shape.is_scalar() {
                return err(format!("%{name}: {what} needs an array of rank 1 or more, got a single value"));
            }
            if *axis > t.shape.rank() {
                return err(format!("%{name}: {what} axis={axis}: the array has rank {}", t.shape.rank()));
            }
            let d = t.shape.0[axis - 1];
            let k = n.unsigned_abs() as usize;
            if k > d {
                return err(format!("%{name}: {what} {n} of {d} items along axis {axis} (no padding here)"));
            }
            let mut dims = t.shape.0.clone();
            dims[axis - 1] = if what == "take" { k } else { d - k };
            Ty {
                scalar: t.scalar,
                shape: Shape(dims),
            }
        }
        Op::Rotate { axis, amounts, arg } => {
            let t = ty_of(*arg);
            if t.shape.is_scalar() {
                return err(format!("%{name}: rotate needs an array of rank 1 or more, got a single value"));
            }
            if *axis > t.shape.rank() {
                return err(format!("%{name}: rotate axis={axis}: the array has rank {}", t.shape.rank()));
            }
            let mut dims = t.shape.0.clone();
            if amounts.len() > 1 {
                dims.insert(0, amounts.len());
            }
            Ty {
                scalar: t.scalar,
                shape: Shape(dims),
            }
        }
        Op::Lookup { axis, idx, arg } => {
            let (ti, ta) = (ty_of(*idx), ty_of(*arg));
            if !ti.scalar.is_int() {
                return err(format!("%{name}: lookup needs Int positions, got {}", ti.scalar));
            }
            if ta.shape.is_scalar() {
                return err(format!(
                    "%{name}: lookup needs an array of rank 1 or more to pick from, got a single value"
                ));
            }
            if *axis > ta.shape.rank() {
                return err(format!("%{name}: lookup axis={axis}: the array has rank {}", ta.shape.rank()));
            }
            if *axis > 1 && ti.shape.rank() > 1 {
                return err(format!(
                    "%{name}: lookup axis={axis}: along a later axis the positions are a vector or a single value (as s_elect_{axis}), got rank {}",
                    ti.shape.rank()
                ));
            }
            let len = ta.shape.0[axis - 1];
            // Positions written in the program are checked here; bound ones when the program runs.
            if let Op::Const(Const::Int(items)) = &preceding[idx.0].op {
                if let Some(bad) = items.iter().find(|i| **i < 1 || **i > len as i64) {
                    return err(format!("%{name}: lookup: index {bad} is outside 1..{len}"));
                }
            }
            let mut dims = ta.shape.0[..axis - 1].to_vec();
            dims.extend_from_slice(&ti.shape.0);
            dims.extend_from_slice(&ta.shape.0[*axis..]);
            Ty {
                scalar: ta.scalar,
                shape: Shape(dims),
            }
        }
        Op::Concat { axis, a, b } => {
            let (ta, tb) = (ty_of(*a), ty_of(*b));
            if ta.scalar != tb.scalar {
                return err(format!(
                    "%{name}: concat needs items of one scalar type, got {} and {}",
                    ta.scalar, tb.scalar
                ));
            }
            // A single value joins a vector as one item.
            let lift = |s: &Shape| if s.is_scalar() { Shape(vec![1]) } else { s.clone() };
            let (sa, sb) = (lift(&ta.shape), lift(&tb.shape));
            if sa.rank() != sb.rank() {
                return err(format!("%{name}: concat: ranks differ, {} and {}", sa, sb));
            }
            if *axis > sa.rank() {
                return err(format!("%{name}: concat axis={axis}: the arrays have rank {}", sa.rank()));
            }
            for (i, (x, y)) in sa.0.iter().zip(&sb.0).enumerate() {
                if i + 1 != *axis && x != y {
                    return err(format!(
                        "%{name}: concat along axis {axis}: the other axes differ, {} and {}",
                        sa, sb
                    ));
                }
            }
            let mut dims = sa.0.clone();
            dims[axis - 1] += sb.0[axis - 1];
            Ty {
                scalar: ta.scalar,
                shape: Shape(dims),
            }
        }
        Op::TopK { k, axis, arg } => {
            let t = ty_of(*arg);
            if !t.scalar.is_num() {
                return err(format!("%{name}: topk needs numbers, got {}", t.scalar));
            }
            if t.shape.is_scalar() {
                return err(format!("%{name}: topk needs an array of rank 1 or more, got a single value"));
            }
            if *axis > t.shape.rank() {
                return err(format!("%{name}: topk axis={axis}: the array has rank {}", t.shape.rank()));
            }
            if *k == 0 {
                return err(format!("%{name}: topk needs a count from 1"));
            }
            Ty {
                scalar: Scalar::Bool,
                shape: t.shape.clone(),
            }
        }
        Op::Reshape { shape, arg } => {
            let t = ty_of(*arg);
            if t.shape.is_empty() && !shape.is_empty() {
                return err(format!("%{name}: reshape {shape} of an empty array: there is no item to repeat"));
            }
            Ty {
                scalar: t.scalar,
                shape: shape.clone(),
            }
        }
        Op::Ravel { arg } => {
            let t = ty_of(*arg);
            Ty {
                scalar: t.scalar,
                shape: Shape(vec![t.shape.len()]),
            }
        }
        Op::Table { op, a, b } => {
            let (ta, tb) = (ty_of(*a), ty_of(*b));
            let scalar = match op {
                TableOp::Left => ta.scalar,
                TableOp::Right => tb.scalar,
                TableOp::Map(m) => {
                    if ta.scalar != tb.scalar {
                        return err(format!(
                            "%{name}: table {m} needs arguments of one scalar type, got {} and {}",
                            ta.scalar, tb.scalar
                        ));
                    }
                    let sc = ta.scalar;
                    match m.kind() {
                        MapKind::Num => require(name, m, sc.is_num(), sc, "a number").map(|_| sc)?,
                        MapKind::Float => require(name, m, sc.is_float(), sc, "a Float (f32 or f64; cast an Int first)").map(|_| sc)?,
                        MapKind::Int => require(name, m, sc.is_int(), sc, "an Int (i32 or i64)").map(|_| sc)?,
                        MapKind::EqCompare => Scalar::Bool,
                        MapKind::OrdCompare => require(name, m, sc.is_num(), sc, "a number").map(|_| Scalar::Bool)?,
                        MapKind::Logic => require(name, m, sc == Scalar::Bool, sc, "a Bool").map(|_| Scalar::Bool)?,
                    }
                }
            };
            let mut dims = ta.shape.0.clone();
            dims.extend_from_slice(&tb.shape.0);
            Ty {
                scalar,
                shape: Shape(dims),
            }
        }
        Op::Cast { op, arg } => Ty {
            scalar: op.to,
            shape: ty_of(*arg).shape.clone(),
        },
        Op::Transpose { perm, arg } => {
            let t = ty_of(*arg);
            let perm = permutation(t.shape.rank(), perm).map_err(|e| crate::Error(format!("%{name}: transpose: {e}")))?;
            Ty {
                scalar: t.scalar,
                shape: transpose_layout(&t.shape, &perm).0,
            }
        }
    };
    if let Some(declared) = &v.ty {
        if *declared != ty {
            return err(format!("%{name}: declared {declared}, computed {ty}"));
        }
    }
    Ok(ty)
}

fn require(name: &str, op: &MapOp, ok: bool, got: Scalar, wanted: &str) -> Result<()> {
    if ok {
        Ok(())
    } else {
        err(format!("%{name}: map {op} needs {wanted}, got {got}"))
    }
}

/// Scalar extension: the one shape the arguments share, a rank-0
/// argument extending to it.
fn extend(name: &str, what: &str, shapes: &[&Shape]) -> Result<Shape> {
    let mut result: Option<&Shape> = None;
    for s in shapes {
        if s.is_scalar() {
            continue;
        }
        match result {
            None => result = Some(s),
            Some(r) if r == *s => {}
            Some(r) => return err(format!("%{name}: {what}: shapes differ, {r} and {s} (only a single value extends)")),
        }
    }
    Ok(result.cloned().unwrap_or_default())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::text::parse;

    fn types_of(src: &str) -> Vec<String> {
        check(parse(src).unwrap()).unwrap().types.iter().map(|t| t.to_string()).collect()
    }

    fn error_of(src: &str) -> String {
        check(parse(src).unwrap()).unwrap_err().0
    }

    #[test]
    fn infers_types_and_shapes() {
        let t = types_of(
            "%a = const i64 [4] 1 2 3 4\n%k = const i64 [] 2\n%b = map mul %k %a\n%m = map gt %b %a\n%s = select %m %a %k\n%r = reduce add %s\n%f = cast f64 %r\n%e = map exp %f\noutput %e\n",
        );
        assert_eq!(
            t,
            ["i64 [4]", "i64 []", "i64 [4]", "bool [4]", "i64 [4]", "i64 []", "f64 []", "f64 []"]
        );
    }

    #[test]
    fn refuses_mismatches() {
        assert_eq!(
            error_of("%a = const i64 [2] 1 2\n%b = const f64 [2] 1.0 2.0\n%c = map add %a %b\noutput %c\n"),
            "%c: map add needs arguments of one scalar type, got i64 and f64"
        );
        assert_eq!(
            error_of("%a = const i64 [2] 1 2\n%c = map div %a %a\noutput %c\n"),
            "%c: map div needs a Float (f32 or f64; cast an Int first), got i64"
        );
        assert_eq!(
            error_of("%a = const f64 [2] 1.0 2.0\n%c = map mod %a %a\noutput %c\n"),
            "%c: map mod needs an Int (i32 or i64), got f64"
        );
        assert_eq!(
            error_of("%a = const i64 [2] 1 2\n%c = map and %a %a\noutput %c\n"),
            "%c: map and needs a Bool, got i64"
        );
        assert_eq!(
            error_of("%a = const i64 [2] 1 2\n%b = const i64 [3] 1 2 3\n%c = map add %a %b\noutput %c\n"),
            "%c: map add: shapes differ, [2] and [3] (only a single value extends)"
        );
        assert_eq!(
            error_of("%a = const i64 [2] 1 2\n%c = select %a %a %a\noutput %c\n"),
            "%c: select needs a Bool condition, got i64"
        );
        assert_eq!(
            error_of("%a = const i64 [] 1\n%c = reduce add %a\noutput %c\n"),
            "%c: reduce add needs an array of rank 1 or more, got a single value"
        );
        assert_eq!(
            error_of("%a = const bool [2] 1 0\n%c = reduce add %a\noutput %c\n"),
            "%c: reduce add needs numbers, got bool"
        );
        assert_eq!(error_of("%a = const i64 [2] 1 2\n"), "the program has no output");
        assert_eq!(
            error_of("%a = const i64 [0]\n%c = reduce add %a\noutput %c\n"),
            "%c: reduce add of an empty array has no value"
        );
    }

    #[test]
    fn reduces_along_an_axis() {
        let t = types_of("%m = const i64 [2 3] 1\n%r = reduce add axis=2 %m\n%c = reduce add axis=1 %m\n%w = reduce add %m\n%v = reduce max axis=1 %r\noutput %v\n");
        assert_eq!(t, ["i64 [2 3]", "i64 [2]", "i64 [3]", "i64 []", "i64 []"]);
        assert_eq!(
            error_of("%m = const i64 [2 3] 1\n%r = reduce add axis=3 %m\noutput %r\n"),
            "%r: reduce add axis=3: the array has rank 2"
        );
        assert_eq!(
            error_of("%m = const i64 [2 0]\n%r = reduce add axis=2 %m\noutput %r\n"),
            "%r: reduce add axis=2: that axis is empty, so there is no value"
        );
    }

    #[test]
    fn inner_products() {
        let t = types_of("%a = const f64 [2 3] 1.0\n%b = const f64 [3 4] 1.0\n%v = const f64 [3] 1.0\n%ab = matmul %a %b\n%av = matmul %a %v\n%va = matmul %v %b\n%vv = matmul %v %v\noutput %ab\n");
        assert_eq!(t[3..], ["f64 [2 4]", "f64 [2]", "f64 [4]", "f64 []"]);
        assert_eq!(
            error_of("%a = const f64 [2 3] 1.0\n%b = const f64 [2 3] 1.0\n%c = matmul %a %b\noutput %c\n"),
            "%c: matmul: the last axis of [2 3] (3) is not the first of [2 3] (2)"
        );
        assert_eq!(
            error_of("%a = const f64 [2] 1.0\n%b = const i64 [2] 1\n%c = matmul %a %b\noutput %c\n"),
            "%c: matmul needs numbers of one scalar type, got f64 and i64"
        );
    }

    #[test]
    fn structure() {
        let t = types_of("%m = const f64 [4 3] 1.0\n%a = take -1 %m\n%b = drop -1 %m\n%c = take 2 %m\n%r = ravel %a\n%i = const i64 [5] 0\n%l = table left %r %i\n%rt = table right %i %r\n%o = table mul %r %r\noutput %o\n");
        assert_eq!(
            t[1..],
            [
                "f64 [1 3]",
                "f64 [3 3]",
                "f64 [2 3]",
                "f64 [3]",
                "i64 [5]",
                "f64 [3 5]",
                "f64 [5 3]",
                "f64 [3 3]"
            ]
        );
        assert_eq!(
            error_of("%m = const f64 [4 3] 1.0\n%a = take 5 %m\noutput %a\n"),
            "%a: take 5 of 4 items along axis 1 (no padding here)"
        );
        assert_eq!(
            error_of("%m = const f64 [4 3] 1.0\n%a = drop -4 axis=2 %m\noutput %a\n"),
            "%a: drop -4 of 3 items along axis 2 (no padding here)"
        );
        assert_eq!(
            error_of("%m = const f64 [4 3] 1.0\n%a = take 1 axis=3 %m\noutput %a\n"),
            "%a: take axis=3: the array has rank 2"
        );
        assert_eq!(
            error_of("%r = const f64 [2] 1.0\n%i = const i64 [2] 0\n%o = table add %r %i\noutput %o\n"),
            "%o: table add needs arguments of one scalar type, got f64 and i64"
        );
    }

    #[test]
    fn windows_operations() {
        // -1 0 1 o_-_3 x on [1 3 4] is [3 1 3 4]; 1 o_- v keeps the shape; d_rop_k; r_eshape repeats.
        let t = types_of("%x = const i64 [1 3 4] 0\n%r = rotate axis=3 -1 0 1 %x\n%rr = rotate axis=3 -1 0 1 %r\n%v = const f64 [5] 1.0\n%o = rotate 1 %v\n%d = drop -1 axis=4 %rr\n%e = drop 1 axis=4 %d\n%w = reshape [9 2] %e\n%k = const i64 [] 7\n%f = reshape [2 2] %k\n%t = take 2 axis=3 %x\noutput %w\n");
        assert_eq!(
            t,
            [
                "i64 [1 3 4]",
                "i64 [3 1 3 4]",
                "i64 [3 3 1 3 4]",
                "f64 [5]",
                "f64 [5]",
                "i64 [3 3 1 2 4]",
                "i64 [3 3 1 1 4]",
                "i64 [9 2]",
                "i64 []",
                "i64 [2 2]",
                "i64 [1 3 2]"
            ]
        );
        assert_eq!(
            error_of("%x = const i64 [2 3] 0\n%r = rotate axis=3 1 %x\noutput %r\n"),
            "%r: rotate axis=3: the array has rank 2"
        );
        assert_eq!(
            error_of("%x = const i64 [0]\n%r = reshape [2 2] %x\noutput %r\n"),
            "%r: reshape [2 2] of an empty array: there is no item to repeat"
        );
    }

    #[test]
    fn concats() {
        let t = types_of("%a = const f64 [2 3] 1.0\n%b = const f64 [1 3] 2.0\n%c = concat %a %b\n%d = concat axis=2 %a %a\n%v = const i64 [2] 1\n%k = const i64 [] 7\n%e = concat %v %k\noutput %c\n");
        assert_eq!(t[2], "f64 [3 3]");
        assert_eq!(t[3], "f64 [2 6]");
        assert_eq!(t[6], "i64 [3]");
        assert_eq!(
            error_of("%a = const f64 [2 3] 1.0\n%b = const f64 [2 2] 2.0\n%c = concat %a %b\noutput %c\n"),
            "%c: concat along axis 1: the other axes differ, [2 3] and [2 2]"
        );
    }

    #[test]
    fn topk_masks() {
        let t =
            types_of("%m = const f64 [3 4] 1.0\n%a = topk 2 %m\n%b = topk 1 axis=1 %m\n%v = const i64 [5] 1\n%c = topk 3 %v\noutput %a\n");
        assert_eq!(t, ["f64 [3 4]", "bool [3 4]", "bool [3 4]", "i64 [5]", "bool [5]"]);
        assert_eq!(
            error_of("%m = const f64 [3 4] 1.0\n%a = topk 2 axis=3 %m\noutput %a\n"),
            "%a: topk axis=3: the array has rank 2"
        );
        assert_eq!(
            error_of("%m = const bool [4] 1\n%a = topk 2 %m\noutput %a\n"),
            "%a: topk needs numbers, got bool"
        );
    }

    #[test]
    fn lookups() {
        // ids s_elect table: a batch of token ids picks rows; 2 s_elect v a single value; 2 1 s_elect_2 m columns.
        let t = types_of("%t = const f64 [5 8] 1.0\n%ids = const i64 [2 3] 1 2 3 4 5 1\n%e = lookup %ids %t\n%v = const i64 [4] 1\n%k = const i64 [] 2\n%one = lookup %k %v\n%m = const i64 [3 2] 1\n%c = const i64 [2] 2 1\n%cols = lookup axis=2 %c %m\n%col = lookup axis=2 %k %m\noutput %e\n");
        assert_eq!(
            t,
            [
                "f64 [5 8]",
                "i64 [2 3]",
                "f64 [2 3 8]",
                "i64 [4]",
                "i64 []",
                "i64 []",
                "i64 [3 2]",
                "i64 [2]",
                "i64 [3 2]",
                "i64 [3]"
            ]
        );
        assert_eq!(
            error_of("%t = const f64 [5 8] 1.0\n%ids = const i64 [2] 0 6\n%e = lookup %ids %t\noutput %e\n"),
            "%e: lookup: index 0 is outside 1..5"
        );
        assert_eq!(
            error_of("%t = const f64 [5 8] 1.0\n%ids = const f64 [2] 1.0\n%e = lookup %ids %t\noutput %e\n"),
            "%e: lookup needs Int positions, got f64"
        );
        assert_eq!(
            error_of("%m = const i64 [3 2] 1\n%i = const i64 [2 2] 1\n%e = lookup axis=2 %i %m\noutput %e\n"),
            "%e: lookup axis=2: along a later axis the positions are a vector or a single value (as s_elect_2), got rank 2"
        );
    }

    #[test]
    fn transposes() {
        // s_hape o_\ 2 3 4 r_eshape 0 is 4 3 2; s_hape 3 1 2 t_ranspose ... is 3 4 2; o_\_23 is 1 3 2.
        let t = types_of("%t = const i64 [2 3 4] 0\n%r = transpose %t\n%p = transpose 3 1 2 %t\n%s = transpose 1 3 2 %t\n%v = const f64 [5] 1.0\n%vt = transpose %v\n%k = const f64 [] 1.0\n%kt = transpose %k\n%m = const i64 [2 3] 0\n%mt = transpose 2 1 %m\noutput %mt\n");
        assert_eq!(
            t,
            [
                "i64 [2 3 4]",
                "i64 [4 3 2]",
                "i64 [3 4 2]",
                "i64 [2 4 3]",
                "f64 [5]",
                "f64 [5]",
                "f64 []",
                "f64 []",
                "i64 [2 3]",
                "i64 [3 2]"
            ]
        );
        assert_eq!(
            error_of("%t = const i64 [2 3 4] 0\n%p = transpose 2 %t\noutput %p\n"),
            "%p: transpose: the permutation lists 1 axis, the array has rank 3"
        );
        assert_eq!(
            error_of("%m = const i64 [2 3] 0\n%p = transpose 1 1 %m\noutput %p\n"),
            "%p: transpose: a permutation lists each axis once, got 1 1"
        );
        assert_eq!(
            error_of("%m = const i64 [2 3] 0\n%p = transpose 1 3 %m\noutput %p\n"),
            "%p: transpose: a permutation lists each axis once, got 1 3"
        );
    }

    #[test]
    fn compares_anything_for_equality() {
        assert_eq!(
            types_of("%a = const bool [2] 1 0\n%c = map eq %a %a\noutput %c\n"),
            ["bool [2]", "bool [2]"]
        );
    }
}
