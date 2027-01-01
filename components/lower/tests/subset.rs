//! The subset as the README states it: one example of each construct it
//! says lowers, and of each it says is refused (VizForge's ask VG3: the
//! README said `^` was refused when it lowered to `map pow`).
use std::path::Path;
use xetal_gpu_xir::{text, Scalar, Shape, Ty};

fn lower(function: &str, scalar: Scalar) -> Result<String, String> {
    let ty = || Ty {
        scalar,
        shape: Shape(vec![4]),
    };
    let params = [("x".to_string(), ty()), ("y".to_string(), ty())];
    xetal_gpu_lower::lower_function(function, &params, Path::new("."), "")
        .map(|l| text::print(&l.program))
        .map_err(|e| e.to_string())
}

#[test]
fn what_the_readme_says_lowers_does() {
    for (function, scalar, expected) in [
        ("{ x y -> (x) ^ 0.5 }", Scalar::F64, "map pow"),
        ("{ x y -> x ^ y }", Scalar::F64, "map pow"),
        ("{ x y -> x ^ 2 }", Scalar::I64, "map pow"),
        ("{ x y -> x d_iv y }", Scalar::I64, "map idiv"),
        ("{ x y -> x m_od y }", Scalar::I64, "map mod"),
        ("{ x y -> s_qrt x }", Scalar::F64, "map sqrt"),
        ("{ x y -> s_in x }", Scalar::F64, "map sin"),
        ("{ x y -> c_os x }", Scalar::F64, "map cos"),
        ("{ x y -> e_xp l_og x }", Scalar::F64, "map exp"),
        ("{ x y -> f_loor a_bs n_eg x }", Scalar::F64, "map abs"),
        ("{ x y -> x c_at y }", Scalar::F64, "concat"),
        ("{ x y -> (2 2 r_eshape x) c_at_2 2 2 r_eshape y }", Scalar::F64, "concat axis=2"),
        ("{ x y -> x '= t_able y }", Scalar::I64, "table eq"),
        ("{ x y -> x '* t_able y }", Scalar::F64, "table mul"),
        ("{ x y -> 2 1 s_elect x }", Scalar::F64, "lookup"),
        ("{ x y -> 1 o_- x }", Scalar::F64, "rotate"),
        ("{ x y -> x '+ '* i_nner y }", Scalar::F64, "matmul"),
        ("{ x y -> 2 '{ v -> v * 2.0 } p_ower x }", Scalar::F64, "map mul"),
    ] {
        let program = lower(function, scalar).unwrap_or_else(|e| panic!("{function}: {e}"));
        assert!(program.contains(expected), "{function}: no `{expected}` in\n{program}");
    }
}

#[test]
fn what_the_readme_says_is_refused_is() {
    for (function, scalar, reason) in [
        ("{ x y -> '+ s_\\ x }", Scalar::F64, "s_\\"),
        ("{ x y -> w_here x > 0.0 }", Scalar::F64, "w_here"),
        ("{ x y -> g_rade x }", Scalar::F64, "g_rade"),
        ("{ x y -> s_ort x }", Scalar::F64, "s_ort"),
        ("{ x y -> u_nique x }", Scalar::I64, "u_nique"),
        ("{ x y -> (x > 0) r_eplicate y }", Scalar::I64, "r_eplicate"),
        ("{ x y -> x i_ndexOf y }", Scalar::I64, "i_ndexOf"),
        ("{ x y -> '{ r -> r + 1.0 } m_ap 2 2 r_eshape x }", Scalar::F64, "m_ap"),
        ("{ x y -> t_anh x }", Scalar::F64, "t_anh"),
        ("{ x y -> x m_od y }", Scalar::F64, "mod needs an Int"),
        ("{ x y -> (f_loor f_irst x) r_eshape y }", Scalar::F64, "a shape known now"),
        ("{ x y -> (x, y) }", Scalar::F64, "a tuple"),
        ("{ x y -> x 'm_ax '+ i_nner y }", Scalar::F64, "i_nner"),
    ] {
        let refusal = lower(function, scalar).expect_err(function);
        assert!(
            refusal.contains(reason),
            "{function}: refused with `{refusal}`, not naming `{reason}`"
        );
    }
}
