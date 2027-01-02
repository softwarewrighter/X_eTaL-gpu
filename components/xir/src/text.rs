//! The text form of a program: one value per line.
//!
//! ```text
//! # a comment runs to the end of the line
//! %a = input i64 [8]
//! %b = const i64 [8] 1 2 3 4 5 6 7 8
//! %k = const f64 [] 2.0
//! %c = map add %a %b
//! %m = map gt %c %b
//! %s = select %m %c %b
//! %r = reduce add %s
//! %f = cast f64 %r
//! output %c
//! output %f
//! ```
//!
//! A shape is `[]` (one value), `[8]` (a vector) or `[2 3]` (a matrix,
//! rows first). A constant lists every item in row order, or one
//! item for every position. Names are letters, digits and
//! underscores; a value is defined before it is used, once.

use std::collections::HashMap;

use crate::ir::*;
use crate::{err, Result};

/// Parse a program from its text.
pub fn parse(src: &str) -> Result<Program> {
    let mut program = Program::default();
    let mut names = HashMap::new();
    for (n, raw) in src.lines().enumerate() {
        let line_no = n + 1;
        let line = match raw.find('#') {
            Some(i) => &raw[..i],
            None => raw,
        };
        let spaced = line.replace('[', " [ ").replace(']', " ] ").replace('=', " = ");
        let toks: Vec<&str> = spaced.split_whitespace().collect();
        if toks.is_empty() {
            continue;
        }
        let at = |msg: String| -> Result<()> { err(format!("line {line_no}: {msg}")) };
        if toks[0] == "output" {
            if toks.len() != 2 {
                at("output takes one value: output %name".into())?;
            }
            let id = reference(&names, toks[1]).map_err(|e| prefix(line_no, e))?;
            program.outputs.push(id);
            continue;
        }
        let name = match toks[0].strip_prefix('%') {
            Some(name) if is_name(name) => name,
            _ => {
                return err(format!(
                    "line {line_no}: a line is `%name = op ...` or `output %name`, got `{}`",
                    toks[0]
                ))
            }
        };
        if names.contains_key(name) {
            at(format!("%{name} is defined twice"))?;
        }
        if toks.get(1) != Some(&"=") {
            at(format!("expected `=` after %{name}"))?;
        }
        let rest = &toks[2..];
        let Some(&kind) = rest.first() else {
            return err(format!("line {line_no}: %{name} has no operation"));
        };
        let (ty, op) = operation(&names, kind, &rest[1..]).map_err(|e| prefix(line_no, e))?;
        names.insert(name.to_string(), ValueId(program.values.len()));
        program.values.push(Value {
            name: name.to_string(),
            ty,
            op,
        });
    }
    Ok(program)
}

fn prefix(line_no: usize, e: crate::Error) -> crate::Error {
    crate::Error(format!("line {line_no}: {}", e.0))
}

fn is_name(s: &str) -> bool {
    let mut chars = s.chars();
    matches!(chars.next(), Some(c) if c.is_ascii_alphabetic() || c == '_') && chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
}

fn reference(names: &HashMap<String, ValueId>, tok: &str) -> Result<ValueId> {
    let Some(name) = tok.strip_prefix('%') else {
        return err(format!("expected a value reference `%name`, got `{tok}`"));
    };
    match names.get(name).copied() {
        Some(id) => Ok(id),
        None => err(format!("%{name} is not defined (a value is defined before it is used)")),
    }
}

fn scalar(tok: &str) -> Result<Scalar> {
    Scalar::parse(tok).ok_or_else(|| crate::Error(format!("expected a scalar type (i32, i64, f32, f64, bool), got `{tok}`")))
}

/// A shape `[ n n ... ]`; returns it and the tokens after it.
fn shape<'a>(toks: &'a [&'a str]) -> Result<(Shape, &'a [&'a str])> {
    if toks.first() != Some(&"[") {
        return err(format!("expected a shape `[...]`, got `{}`", toks.first().unwrap_or(&"")));
    }
    let mut dims = Vec::new();
    let mut i = 1;
    loop {
        let Some(&t) = toks.get(i) else { return err("unclosed shape `[`") };
        if t == "]" {
            break;
        }
        let n: usize = t
            .parse()
            .map_err(|_| crate::Error(format!("a shape holds whole numbers, got `{t}`")))?;
        dims.push(n);
        i += 1;
    }
    Ok((Shape(dims), &toks[i + 1..]))
}

fn operation(names: &HashMap<String, ValueId>, kind: &str, rest: &[&str]) -> Result<(Option<Ty>, Op)> {
    match kind {
        "predicated" => {
            if rest.len()!=2 {return err("predicated takes a predicate and encoded operation");}
            let cond=reference(names,rest[0])?;
            let line=decode_message(rest[1])?;
            // Tokenized as a top-level line is (`=` spaced too: lookup axis=2).
            let spaced=line.replace('['," [ ").replace(']'," ] ").replace('='," = ");
            let tokens:Vec<&str>=spaced.split_whitespace().collect();
            if tokens.is_empty() {return err("predicated operation is empty");}
            let (ty,op)=operation(names,tokens[0],&tokens[1..])?;
            Ok((ty,Op::Predicated {cond,op:Box::new(op)}))
        }
        "region" => {
            let split = rest.iter().position(|s| *s == "body").ok_or_else(|| crate::Error("region requires body token".into()))?;
            if split < 2 || rest.len() != split+2 { return err("region MODE %arg ... body ENCODED"); }
            let kind = if rest[0] == "each" { RegionKind::Each } else if rest[0] == "once" { RegionKind::Once } else if rest[0] == "repeat-dynamic" {RegionKind::RepeatDynamic} else {
                RegionKind::Repeat(rest[0].strip_prefix("repeat:").and_then(|s| s.parse().ok()).ok_or_else(|| crate::Error("region mode is each or repeat:COUNT".into()))?)
            };
            let args = rest[1..split].iter().map(|s| reference(names,s)).collect::<Result<Vec<_>>>()?;
            let body = Box::new(parse(&decode_message(rest[split+1])?)?);
            Ok((None, Op::Region { kind, args, body }))
        }
        "input" => {
            let (sc, rest) = typed(rest)?;
            if !rest.is_empty() {
                return err(format!("input takes a scalar type and a shape, got extra `{}`", rest.join(" ")));
            }
            Ok((Some(sc), Op::Input))
        }
        "const" => {
            let (ty, items) = typed(rest)?;
            let n = ty.shape.len();
            if items.len() != n && items.len() != 1 {
                return err(format!(
                    "const {} needs {n} item{} (or one for every position), got {}",
                    ty,
                    if n == 1 { "" } else { "s" },
                    items.len()
                ));
            }
            let c = match ty.scalar {
                Scalar::I32 | Scalar::I64 => Const::Int(items.iter().map(|t| int(t)).collect::<Result<_>>()?),
                Scalar::F32 | Scalar::F64 => Const::Float(items.iter().map(|t| float(t)).collect::<Result<_>>()?),
                Scalar::Bool => Const::Bool(items.iter().map(|t| boolean(t)).collect::<Result<_>>()?),
            };
            Ok((Some(ty), Op::Const(c)))
        }
        "map" => {
            let Some(&name) = rest.first() else {
                return err("map needs an operation: map add %a %b");
            };
            let op = MapOp::parse(name).ok_or_else(|| {
                crate::Error(format!(
                    "unknown map operation `{name}` (one of {})",
                    MapOp::ALL.iter().map(|o| o.name()).collect::<Vec<_>>().join(", ")
                ))
            })?;
            let args: Vec<ValueId> = rest[1..].iter().map(|t| reference(names, t)).collect::<Result<_>>()?;
            if args.len() != op.arity() {
                return err(format!(
                    "map {op} takes {} argument{}, got {}",
                    op.arity(),
                    if op.arity() == 1 { "" } else { "s" },
                    args.len()
                ));
            }
            Ok((None, Op::Map { op, args }))
        }
        "guard" => {
            if rest.len() != 2 { return err("guard takes a condition and hex message: guard %cond x..."); }
            Ok((None, Op::Guard { cond: reference(names, rest[0])?, message: decode_message(rest[1])? }))
        }
        "select" => {
            if rest.len() != 3 {
                return err("select takes three values: select %cond %a %b");
            }
            Ok((
                None,
                Op::Select {
                    cond: reference(names, rest[0])?,
                    a: reference(names, rest[1])?,
                    b: reference(names, rest[2])?,
                },
            ))
        }
        "reduce" => {
            // `reduce add %v`, or `reduce add axis=2 %m` (the `=` arrives spaced).
            let (rest, axis) = match rest {
                [op, "axis", "=", n, v] => {
                    let axis: usize = n
                        .parse()
                        .ok()
                        .filter(|a| *a >= 1)
                        .ok_or_else(|| crate::Error(format!("an axis is a whole number from 1, got `{n}`")))?;
                    (vec![*op, *v], Some(axis))
                }
                _ => (rest.to_vec(), None),
            };
            if rest.len() != 2 {
                return err("reduce takes an operation, an optional axis and a value: reduce add %v, reduce add axis=2 %m");
            }
            let op = ReduceOp::parse(rest[0]).ok_or_else(|| {
                crate::Error(format!(
                    "unknown reduce operation `{}` (one of {})",
                    rest[0],
                    ReduceOp::ALL.iter().map(|o| o.name()).collect::<Vec<_>>().join(", ")
                ))
            })?;
            Ok((
                None,
                Op::Reduce {
                    op,
                    arg: reference(names, rest[1])?,
                    axis,
                },
            ))
        }
        "cast" => {
            if rest.len() != 2 {
                return err("cast takes a scalar type and a value: cast f64 %a");
            }
            let to = scalar(rest[0])?;
            Ok((
                None,
                Op::Cast {
                    op: CastOp { to },
                    arg: reference(names, rest[1])?,
                },
            ))
        }
        "take" | "drop" => {
            // `take 2 %m`, or `take -1 axis=3 %t` (the `=` arrives spaced).
            let (n, axis, v) = match rest {
                [n, v] => (*n, 1, *v),
                [n, "axis", "=", k, v] => (*n, axis_number(k)?, *v),
                _ => {
                    return err(format!(
                        "{kind} takes a count, an optional axis and a value: {kind} 2 %m, {kind} -1 axis=3 %t (a negative count from the end)"
                    ))
                }
            };
            let n: i64 = n
                .parse()
                .map_err(|_| crate::Error(format!("{kind}: a count is a whole number, got `{n}`")))?;
            let arg = reference(names, v)?;
            Ok((
                None,
                if kind == "take" {
                    Op::Take { n, axis, arg }
                } else {
                    Op::Drop { n, axis, arg }
                },
            ))
        }
        "rotate" => {
            // `rotate 1 %v`, or `rotate axis=3 -1 0 1 %x`: one copy per amount.
            let (axis, rest) = match rest {
                ["axis", "=", k, rest @ ..] => (axis_number(k)?, rest),
                _ => (1, rest),
            };
            let Some((last, amounts)) = rest.split_last() else {
                return err("rotate takes an optional axis, one or more amounts and a value: rotate 1 %v, rotate axis=3 -1 0 1 %x");
            };
            if amounts.is_empty() {
                return err("rotate needs at least one amount: rotate 1 %v, rotate axis=3 -1 0 1 %x");
            }
            let amounts: Vec<i64> = amounts
                .iter()
                .map(|t| {
                    t.parse()
                        .map_err(|_| crate::Error(format!("rotate: an amount is a whole number, got `{t}`")))
                })
                .collect::<Result<_>>()?;
            Ok((
                None,
                Op::Rotate {
                    axis,
                    amounts,
                    arg: reference(names, last)?,
                },
            ))
        }
        "lookup" => {
            // `lookup %ids %table`, or `lookup axis=2 %i %m` (the `=` arrives spaced).
            let (axis, rest) = match rest {
                ["axis", "=", k, rest @ ..] => (axis_number(k)?, rest),
                _ => (1, rest),
            };
            if rest.len() != 2 {
                return err("lookup takes an optional axis, the positions and a value: lookup %ids %table, lookup axis=2 %i %m");
            }
            Ok((
                None,
                Op::Lookup {
                    axis,
                    idx: reference(names, rest[0])?,
                    arg: reference(names, rest[1])?,
                },
            ))
        }
        "topk" => {
            // `topk 2 %m` (along the last axis), or `topk 2 axis=1 %m`.
            let (k, axis, v) = match rest {
                [k, v] => (*k, None, *v),
                [k, "axis", "=", a, v] => (*k, Some(axis_number(a)?), *v),
                _ => return err("topk takes a count, an optional axis and a value: topk 2 %m, topk 2 axis=1 %m"),
            };
            let k: usize = k
                .parse()
                .ok()
                .filter(|k| *k >= 1)
                .ok_or_else(|| crate::Error(format!("topk: a count is a whole number from 1, got `{k}`")))?;
            Ok((
                None,
                Op::TopK {
                    k,
                    axis: axis.unwrap_or(0),
                    arg: reference(names, v)?,
                },
            ))
        }
        "concat" => {
            // `concat %a %b` (along the first axis), or `concat axis=2 %a %b`.
            let (axis, rest) = match rest {
                ["axis", "=", k, rest @ ..] => (axis_number(k)?, rest),
                _ => (1, rest),
            };
            if rest.len() != 2 {
                return err("concat takes an optional axis and two values: concat %a %b, concat axis=2 %a %b");
            }
            Ok((
                None,
                Op::Concat {
                    axis,
                    a: reference(names, rest[0])?,
                    b: reference(names, rest[1])?,
                },
            ))
        }
        "reshape" => {
            let (shape, rest) = shape(rest)?;
            if rest.len() != 1 {
                return err("reshape takes a shape and a value: reshape [2 3] %v");
            }
            Ok((
                None,
                Op::Reshape {
                    shape,
                    arg: reference(names, rest[0])?,
                },
            ))
        }
        "ravel" => {
            if rest.len() != 1 {
                return err("ravel takes one value: ravel %m");
            }
            Ok((
                None,
                Op::Ravel {
                    arg: reference(names, rest[0])?,
                },
            ))
        }
        "table" => {
            if rest.len() != 3 {
                return err("table takes an operation and two values: table mul %a %b, table left %a %b");
            }
            let op = TableOp::parse(rest[0]).ok_or_else(|| {
                crate::Error(format!(
                    "unknown table operation `{}` (a two-argument map operation, left or right)",
                    rest[0]
                ))
            })?;
            Ok((
                None,
                Op::Table {
                    op,
                    a: reference(names, rest[1])?,
                    b: reference(names, rest[2])?,
                },
            ))
        }
        "transpose" => {
            let Some((last, axes)) = rest.split_last() else {
                return err("transpose takes an optional permutation and a value: transpose %m, transpose 3 1 2 %t");
            };
            let perm: Vec<usize> = axes
                .iter()
                .map(|t| {
                    t.parse::<usize>()
                        .ok()
                        .filter(|a| *a >= 1)
                        .ok_or_else(|| crate::Error(format!("transpose: an axis is a whole number from 1, got `{t}`")))
                })
                .collect::<Result<_>>()?;
            Ok((
                None,
                Op::Transpose {
                    perm: if perm.is_empty() { None } else { Some(perm) },
                    arg: reference(names, last)?,
                },
            ))
        }
        "matmul" => {
            if rest.len() != 2 {
                return err("matmul takes two values: matmul %a %b");
            }
            Ok((
                None,
                Op::Matmul {
                    a: reference(names, rest[0])?,
                    b: reference(names, rest[1])?,
                },
            ))
        }
        other => err(format!(
            "unknown operation `{other}` (input, const, map, select, reduce, cast, matmul, take, drop, ravel, table, transpose, rotate, reshape, lookup, topk, concat)"
        )),
    }
}

/// An axis as written after `axis=`: a whole number from 1.
fn axis_number(t: &str) -> Result<usize> {
    t.parse()
        .ok()
        .filter(|a| *a >= 1)
        .ok_or_else(|| crate::Error(format!("an axis is a whole number from 1, got `{t}`")))
}

/// `scalar shape ...`: the type and the tokens after it.
fn typed<'a>(toks: &'a [&'a str]) -> Result<(Ty, &'a [&'a str])> {
    let Some(&s) = toks.first() else {
        return err("expected a scalar type and a shape");
    };
    let sc = scalar(s)?;
    let (sh, rest) = shape(&toks[1..])?;
    Ok((Ty { scalar: sc, shape: sh }, rest))
}

fn int(t: &str) -> Result<i64> {
    t.parse().map_err(|_| crate::Error(format!("not an Int: `{t}`")))
}

fn float(t: &str) -> Result<f64> {
    match t {
        "inf" => Ok(f64::INFINITY),
        "-inf" => Ok(f64::NEG_INFINITY),
        _ => t.parse().map_err(|_| crate::Error(format!("not a Float: `{t}`"))),
    }
}

fn boolean(t: &str) -> Result<bool> {
    match t {
        "0" | "false" => Ok(false),
        "1" | "true" => Ok(true),
        _ => err(format!("not a Bool (0, 1, false, true): `{t}`")),
    }
}

/// Print a program in the text form; `parse(&print(p)) == p`.
pub fn print(program: &Program) -> String {
    let mut out = String::new();
    let name = |id: ValueId| format!("%{}", program.value(id).name);
    for v in &program.values {
        out.push_str(&format!("%{} = {}\n", v.name, print_operation(program, v)));
    }
    for o in &program.outputs {
        out.push_str(&format!("output {}\n", name(*o)));
    }
    out
}

fn print_operation(program: &Program, v: &Value) -> String {
    let mut out = String::new();
    let name = |id: ValueId| format!("%{}", program.value(id).name);
    match &v.op {
        Op::Predicated { cond, op } => {
            let operation = print_operation(
                program,
                &Value {
                    name: v.name.clone(),
                    ty: v.ty.clone(),
                    op: (**op).clone(),
                },
            );
            out.push_str(&format!("predicated {} {}", name(*cond), encode_message(&operation)));
        }
        Op::Region { kind, args, body } => {
            let mode = match kind {
                RegionKind::Each => "each".into(),
                RegionKind::Once => "once".into(),
                RegionKind::RepeatDynamic => "repeat-dynamic".into(),
                RegionKind::Repeat(n) => format!("repeat:{n}"),
            };
            out.push_str(&format!(
                "region {mode} {} body {}",
                args.iter().map(|id| name(*id)).collect::<Vec<_>>().join(" "),
                encode_message(&print(body))
            ));
        }
        Op::Input => out.push_str(&format!("input {}", v.ty.as_ref().expect("an input declares its type"))),
        Op::Const(c) => {
            out.push_str(&format!("const {}", v.ty.as_ref().expect("a const declares its type")));
            match c {
                Const::Int(items) => items.iter().for_each(|x| out.push_str(&format!(" {x}"))),
                Const::Float(items) => items.iter().for_each(|x| out.push_str(&format!(" {}", crate::format::float(*x)))),
                Const::Bool(items) => items.iter().for_each(|x| out.push_str(if *x { " 1" } else { " 0" })),
            }
        }
        Op::Map { op, args } => {
            out.push_str(&format!("map {op}"));
            args.iter().for_each(|a| out.push_str(&format!(" {}", name(*a))));
        }
        Op::Guard { cond, message } => out.push_str(&format!("guard {} {}", name(*cond), encode_message(message))),
        Op::Select { cond, a, b } => out.push_str(&format!("select {} {} {}", name(*cond), name(*a), name(*b))),
        Op::Reduce { op, arg, axis } => match axis {
            Some(a) => out.push_str(&format!("reduce {op} axis={a} {}", name(*arg))),
            None => out.push_str(&format!("reduce {op} {}", name(*arg))),
        },
        Op::Cast { op, arg } => out.push_str(&format!("cast {} {}", op.to, name(*arg))),
        Op::Matmul { a, b } => out.push_str(&format!("matmul {} {}", name(*a), name(*b))),
        Op::Take { n, axis, arg } | Op::Drop { n, axis, arg } => {
            let what = if matches!(v.op, Op::Take { .. }) { "take" } else { "drop" };
            if *axis == 1 {
                out.push_str(&format!("{what} {n} {}", name(*arg)));
            } else {
                out.push_str(&format!("{what} {n} axis={axis} {}", name(*arg)));
            }
        }
        Op::Rotate { axis, amounts, arg } => {
            let amounts = amounts.iter().map(|a| a.to_string()).collect::<Vec<_>>().join(" ");
            if *axis == 1 {
                out.push_str(&format!("rotate {amounts} {}", name(*arg)));
            } else {
                out.push_str(&format!("rotate axis={axis} {amounts} {}", name(*arg)));
            }
        }
        Op::Reshape { shape, arg } => out.push_str(&format!("reshape {shape} {}", name(*arg))),
        Op::Concat { axis: 1, a, b } => out.push_str(&format!("concat {} {}", name(*a), name(*b))),
        Op::Concat { axis, a, b } => out.push_str(&format!("concat axis={axis} {} {}", name(*a), name(*b))),
        Op::TopK { k, axis: 0, arg } => out.push_str(&format!("topk {k} {}", name(*arg))),
        Op::TopK { k, axis, arg } => out.push_str(&format!("topk {k} axis={axis} {}", name(*arg))),
        Op::Lookup { axis: 1, idx, arg } => out.push_str(&format!("lookup {} {}", name(*idx), name(*arg))),
        Op::Lookup { axis, idx, arg } => out.push_str(&format!("lookup axis={axis} {} {}", name(*idx), name(*arg))),
        Op::Ravel { arg } => out.push_str(&format!("ravel {}", name(*arg))),
        Op::Table { op, a, b } => out.push_str(&format!("table {op} {} {}", name(*a), name(*b))),
        Op::Transpose { perm: None, arg } => out.push_str(&format!("transpose {}", name(*arg))),
        Op::Transpose { perm: Some(p), arg } => out.push_str(&format!(
            "transpose {} {}",
            p.iter().map(|a| a.to_string()).collect::<Vec<_>>().join(" "),
            name(*arg)
        )),
    }
    out
}

/// A single text token for arbitrary UTF-8 guard messages, including empty ones.
pub fn encode_message(message: &str) -> String {
    let mut out = String::from("x");
    for byte in message.bytes() {
        use std::fmt::Write;
        let _ = write!(out, "{byte:02x}");
    }
    out
}
fn decode_message(token: &str) -> Result<String> {
    let hex = token
        .strip_prefix('x')
        .ok_or_else(|| crate::Error("guard message must start with x".into()))?;
    if hex.len() % 2 != 0 || !hex.is_ascii() {
        return err("guard message must contain hexadecimal byte pairs");
    }
    let bytes = (0..hex.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&hex[i..i + 2], 16).map_err(|_| crate::Error("guard message contains a non-hex byte".into())))
        .collect::<Result<Vec<_>>>()?;
    String::from_utf8(bytes).map_err(|_| crate::Error("guard message is not UTF-8".into()))
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE: &str = "\
%a = input i64 [8]
%b = const i64 [8] 1 2 3 4 5 6 7 8
%k = const f64 [] 2.0
%c = map add %a %b
%m = map gt %c %b
%s = select %m %c %b
%r = reduce add %s
%f = cast f64 %r
%t = const bool [2] 1 0
%mm = const i64 [2 3] 1 2 3 4 5 6
%rs = reduce max axis=2 %mm
%v = const i64 [3] 1 0 2
%mv = matmul %mm %v
%tk = take -1 %mm
%dr = drop 1 %mm
%rv = ravel %tk
%tb = table left %v %rv
%tr = transpose %mm
%tp = transpose 2 1 %mm
%tx = take -1 axis=2 %mm
%ro = rotate 1 %v
%ra = rotate axis=2 -1 0 1 %mm
%rh = reshape [3 2] %mm
%lk = lookup %v %mm
%lc = lookup axis=2 %v %mm
%tk2 = topk 2 %mm
%tk1 = topk 1 axis=1 %mm
%cc = concat %mm %mm
%cc2 = concat axis=2 %mm %mm
output %c
output %f
";

    #[test]
    fn predicated_inner_operations_round_trip_spaced_tokens() {
        // The inner line is tokenized as a top-level line is: `axis=2` too.
        let mut p = parse("%pb = const bool [] 1\n%v = const i64 [3] 1 0 2\n%mm = const i64 [2 3] 1 2 3 4 5 6\noutput %mm\n").unwrap();
        p.values.push(crate::Value {
            name: "lc".into(),
            ty: None,
            op: Op::Predicated {
                cond: ValueId(0),
                op: Box::new(Op::Lookup {
                    axis: 2,
                    idx: ValueId(1),
                    arg: ValueId(2),
                }),
            },
        });
        p.outputs = vec![ValueId(3)];
        assert_eq!(parse(&print(&p)).unwrap(), p);
    }

    #[test]
    fn round_trips() {
        let p = parse(SAMPLE).unwrap();
        assert_eq!(print(&p), SAMPLE);
        assert_eq!(parse(&print(&p)).unwrap(), p);
    }

    #[test]
    fn comments_and_spacing() {
        let p = parse("# hello\n  %a=const i64 [ 2 ] 1 2 # two\n\noutput %a\n").unwrap();
        assert_eq!(p.values.len(), 1);
        assert_eq!(p.outputs, vec![ValueId(0)]);
        assert_eq!(p.value(ValueId(0)).ty.as_ref().unwrap().shape, Shape(vec![2]));
    }

    #[test]
    fn one_item_fills() {
        let p = parse("%z = const f64 [4] 0.0\n").unwrap();
        assert_eq!(p.value(ValueId(0)).op, Op::Const(Const::Float(vec![0.0])));
    }

    #[test]
    fn errors_name_the_line() {
        let e = |s: &str| parse(s).unwrap_err().0;
        assert_eq!(
            e("%a = const i64 [2] 1 2 3\n"),
            "line 1: const i64 [2] needs 2 items (or one for every position), got 3"
        );
        assert_eq!(
            e("%a = const i64 [1] 1\n%b = map add %a %c\n"),
            "line 2: %c is not defined (a value is defined before it is used)"
        );
        assert_eq!(e("%a = const i64 [1] 1\n%a = const i64 [1] 2\n"), "line 2: %a is defined twice");
        assert_eq!(
            e("%a = const i64 [1] 1\n%b = map neg %a %a\n"),
            "line 2: map neg takes 1 argument, got 2"
        );
        assert_eq!(e("%a = const i64 [1] 1\n%b = map plus %a\n"), "line 2: unknown map operation `plus` (one of add, sub, mul, div, idiv, mod, min, max, neg, abs, exp, log, eq, ne, lt, le, gt, ge, and, or, not, pow, cos, sin, sqrt)");
        assert_eq!(
            e("%a = input i6 [1]\n"),
            "line 1: expected a scalar type (i32, i64, f32, f64, bool), got `i6`"
        );
        assert_eq!(e("%a = input i64 [1\n"), "line 1: unclosed shape `[`");
        assert_eq!(
            e("a = input i64 [1]\n"),
            "line 1: a line is `%name = op ...` or `output %name`, got `a`"
        );
        assert_eq!(
            e("%a = frob\n"),
            "line 1: unknown operation `frob` (input, const, map, select, reduce, cast, matmul, take, drop, ravel, table, transpose, rotate, reshape, lookup, topk, concat)"
        );
        assert_eq!(
            e("%a = const i64 [2 2] 1\n%b = rotate axis=0 1 %a\n"),
            "line 2: an axis is a whole number from 1, got `0`"
        );
        assert_eq!(
            e("%a = const i64 [2 2] 1\n%b = rotate %a\n"),
            "line 2: rotate needs at least one amount: rotate 1 %v, rotate axis=3 -1 0 1 %x"
        );
        assert_eq!(
            e("%a = const i64 [2 2] 1\n%b = reshape [3] %a %a\n"),
            "line 2: reshape takes a shape and a value: reshape [2 3] %v"
        );
        assert_eq!(
            e("%a = const i64 [2 2] 1\n%b = transpose 2 0 %a\n"),
            "line 2: transpose: an axis is a whole number from 1, got `0`"
        );
        assert_eq!(
            e("%a = transpose\n"),
            "line 1: transpose takes an optional permutation and a value: transpose %m, transpose 3 1 2 %t"
        );
        assert_eq!(e("%a = const bool [1] 2\n"), "line 1: not a Bool (0, 1, false, true): `2`");
    }
}
