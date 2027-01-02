#!/usr/bin/env python3
"""Benchmark the shared X_eTaL logo ray tracer on CPU and GPU.

Four implementations are measured, each on the source shape it actually
runs in production, with every pairing labeled:

- pinned evaluator on the regions channel-adapter source (the exact
  program the GPU runs; about 1.3 s a pixel, so only tiny sizes);
- XIR interpreter (compiled Rust, single thread, f64) on the regions
  source (the matched-source, matched-precision CPU baseline);
- pinned evaluator on the plain full-frame source (the production CPU
  rendering path, as the recorded native still used, in one frame
  instead of strips);
- OpenCL GPU in f64 and f32 on the regions source: cold setup/upload
  from the first repeat, then resident warm repeats with device kernel
  events, host launch wall, readback and total wall.

The recorded evidence was measured with the first regions adapter, which
traced each pixel three times, so its comparisons of the plain-source
evaluator against the GPU are biased against the GPU and say so; the
mapped-cell adapter (step 053) traces once, and a fresh --run measures
that program instead (caches are keyed by the source's hash).
Pixel correctness is checked before any timing at every point:
the evaluator is the specification where it runs; above its cap the
interpreter carries the reference; above that the plain evaluator's
display channel checks the GPU display, and f32 is always checked
against f64. Medians and min..max spread over repeats; speedup is CPU
median / GPU median, reported even when it is a slowdown.

--check verifies the committed report matches the committed evidence.
"""
import argparse
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import platform
import statistics
import subprocess
import time

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("ray_regions", ROOT / "scripts/ray-render-regions.py")
regions = importlib.util.module_from_spec(spec)
spec.loader.exec_module(regions)
codec = regions.codec

EVIDENCE = ROOT / "docs/evidence/rtx5060-ray-bench.json"
REPORT = ROOT / "docs/rtx5060-ray-bench.md"


def run_quiet(command, env):
    result = subprocess.run(command, env=env, text=True, capture_output=True)
    if result.returncode:
        raise RuntimeError(f"{' '.join(command[:2])} failed:\n{result.stderr[-1500:]}")
    return result


def parse_opencl_timings(stderr):
    rows = []
    for line in stderr.splitlines():
        if not line.startswith("repeat "):
            continue
        fields = {}
        for key in ("setup", "upload", "kernels", "launches", "download", "total"):
            marker = f"{key} "
            i = line.index(marker) + len(marker)
            fields[key] = float(line[i:].split(" ")[0])
        rows.append(fields)
    return rows


def parse_cpu_timings(stderr):
    return [float(line.split("total ")[1].split(" ")[0])
            for line in stderr.splitlines() if line.startswith("repeat ")]


def spread(values):
    return dict(median=statistics.median(values), low=min(values), high=max(values),
                count=len(values))


def worst_relative(reference, candidate):
    a = [float(v) for v in reference.split()]
    b = [float(v) for v in candidate.split()]
    if len(a) != len(b):
        raise ValueError(f"length mismatch: {len(a)} vs {len(b)}")
    return max(abs(x - y) / (1 + abs(x)) for x, y in zip(a, b))


def check(reference, candidate, tolerance, label):
    worst = worst_relative(reference, candidate)
    if worst > tolerance:
        raise ValueError(f"correctness {label}: worst relative {worst} beyond {tolerance}")
    print(f"  correctness {label}: worst relative {worst:.3g} (tolerance {tolerance:g})",
          flush=True)
    return worst


F32_BULK = 1e-4
F32_FLIP_FRACTION = 1e-3


def check_f32(reference, candidate, label):
    """f32 flips visibility ties at silhouette and shadow edges, so the
    check is: nearly every element within F32_BULK, flipped elements (a
    whole different shading path) rarer than F32_FLIP_FRACTION."""
    a = [float(v) for v in reference.split()]
    b = [float(v) for v in candidate.split()]
    if len(a) != len(b):
        raise ValueError(f"length mismatch: {len(a)} vs {len(b)}")
    errors = [abs(x - y) / (1 + abs(x)) for x, y in zip(a, b)]
    beyond = sum(1 for e in errors if e > F32_BULK)
    fraction = beyond / len(errors)
    if fraction > F32_FLIP_FRACTION:
        raise ValueError(
            f"correctness {label}: {beyond} of {len(errors)} elements beyond "
            f"{F32_BULK:g} ({fraction:.2e} > {F32_FLIP_FRACTION:g})")
    print(f"  correctness {label}: {beyond} of {len(errors)} elements beyond "
          f"{F32_BULK:g}, worst {max(errors):.3g}", flush=True)
    return dict(worst=max(errors), elements=len(errors), beyond_bulk=beyond,
                flip_fraction=fraction)


def environment(tool):
    devices = subprocess.check_output([str(tool), "devices"], text=True).strip()
    cpu = ""
    for line in Path("/proc/cpuinfo").read_text().splitlines():
        if line.startswith("model name"):
            cpu = line.split(":", 1)[1].strip()
            break
    smi = subprocess.run(["nvidia-smi", "--query-gpu=driver_version,name", "--format=csv,noheader"],
                         capture_output=True, text=True)
    return dict(cpu=cpu, cpu_threads=os.cpu_count(), interpreter_threads=1,
                gpu=devices.splitlines()[0] if devices else "",
                nvidia=smi.stdout.strip() if smi.returncode == 0 else "",
                platform=platform.platform(),
                xetal=(ROOT / "XETAL_COMMIT").read_text().strip(),
                libraries=(ROOT / "XETAL_LIBRARIES_COMMIT").read_text().strip(),
                renderer_binary_sha256=hashlib.sha256(tool.read_bytes()).hexdigest())


def plain_source(width, height):
    source = (ROOT / "examples/ray/logo.xtl").read_text()
    return codec.prepare_source(source, width, height, 0.0, 0, height, 1, "logo")


def bench_resolution(width, height, a, env, tool, out_dir):
    count = width * height
    print(f"{width}x{height}:", flush=True)
    source = regions.prepare(width, height, 0.0, "logo")
    src = out_dir / f"logo-{width}x{height}.xtl"
    src.write_text(source)
    cache = out_dir / f"point-{width}x{height}.json"
    settings = dict(device=a.device, repeats=a.repeats,
                    source_sha256=hashlib.sha256(source.encode()).hexdigest())
    if cache.exists():
        cached = json.loads(cache.read_text())
        if cached.get("settings") == settings:
            print("  cached from an earlier run", flush=True)
            return cached["point"]
    point = dict(width=width, height=height, pixels=count,
                 regions_source_sha256=hashlib.sha256(source.encode()).hexdigest(),
                 correctness={})
    run_evaluator_regions = count <= a.evaluator_max_pixels
    run_interpreter = count <= a.interpreter_max_pixels
    run_evaluator_plain = count <= a.plain_max_pixels
    eva = str(ROOT / "bin/xetal")

    # Untimed correctness runs first; the reference cascades by cost.
    gpu64 = regions.split_outputs(run_quiet(
        [str(tool), "run", str(src), "--regions", "--device", a.device, "--float", "f64"],
        env).stdout, width, height)
    gpu32 = regions.split_outputs(run_quiet(
        [str(tool), "run", str(src), "--regions", "--device", a.device, "--float", "f32"],
        env).stdout, width, height)
    point["correctness"]["gpu_f32_vs_f64_linear"] = check_f32(
        gpu64[0], gpu32[0], "GPU f32 vs GPU f64 (mixed precision)")
    interp = None
    if run_interpreter:
        interp = regions.split_outputs(run_quiet(
            [str(tool), "run", str(src), "--regions", "--device", "cpu"], env).stdout,
            width, height)
        point["correctness"]["gpu_f64_vs_interpreter_linear"] = check(
            interp[0], gpu64[0], 1e-12, "GPU f64 vs interpreter (matched f64)")
    if run_evaluator_regions:
        reference = regions.split_outputs(run_quiet(
            [eva, "run", "--seed", "1", "--ascii", str(src)], env).stdout, width, height)
        point["correctness"]["interpreter_vs_evaluator_linear"] = check(
            reference[0], interp[0], 1e-12, "interpreter vs evaluator (regions source)")
    plain = None
    if run_evaluator_plain:
        psrc = out_dir / f"logo-plain-{width}x{height}.xtl"
        ptext = plain_source(width, height)
        psrc.write_text(ptext)
        point["plain_source_sha256"] = hashlib.sha256(ptext.encode()).hexdigest()
        plain = run_quiet([eva, "run", "--seed", "1", "--ascii", str(psrc)], env).stdout
        point["correctness"]["gpu_f64_display_vs_plain_evaluator"] = check(
            plain, gpu64[1], 1e-9, "GPU f64 display vs plain-source evaluator display")

    # Timing.
    if run_evaluator_regions:
        walls = []
        for _ in range(min(a.repeats, 3)):
            start = time.monotonic()
            run_quiet([eva, "run", "--seed", "1", "--ascii", str(src)], env)
            walls.append((time.monotonic() - start) * 1000)
        point["evaluator_regions_process_ms"] = spread(walls)
    if run_evaluator_plain:
        walls = []
        for _ in range(min(a.repeats, 3)):
            start = time.monotonic()
            run_quiet([eva, "run", "--seed", "1", "--ascii",
                       str(out_dir / f"logo-plain-{width}x{height}.xtl")], env)
            walls.append((time.monotonic() - start) * 1000)
        point["evaluator_plain_process_ms"] = spread(walls)
    if run_interpreter:
        repeats = max(2, min(a.repeats, a.interpreter_repeats))
        print(f"  timing interpreter, {repeats} repeats", flush=True)
        timed = run_quiet([str(tool), "run", str(src), "--regions", "--device", "cpu",
                           "--time", "--repeat", str(repeats)], env)
        point["interpreter_ms"] = spread(parse_cpu_timings(timed.stderr))
    for name in ("f64", "f32"):
        print(f"  timing GPU {name}, 1 cold + {a.repeats} warm repeats", flush=True)
        timed = run_quiet([str(tool), "run", str(src), "--regions", "--device", a.device,
                           "--float", name, "--time", "--repeat", str(a.repeats + 1)], env)
        rows = parse_opencl_timings(timed.stderr)
        cold, warm = rows[0], rows[1:]
        point[f"gpu_{name}"] = dict(
            cold_setup_ms=cold["setup"], cold_upload_ms=cold["upload"],
            cold_total_ms=cold["total"],
            warm_kernels_ms=spread([r["kernels"] for r in warm]),
            warm_launches_ms=spread([r["launches"] for r in warm]),
            warm_download_ms=spread([r["download"] for r in warm]),
            warm_total_ms=spread([r["total"] for r in warm]))

    start = time.monotonic()
    pixels = codec.rgb8(gpu64[1], width, height)
    codec.write_tiff(out_dir / f"logo-{width}x{height}.tif", width, height, pixels)
    (out_dir / f"logo-{width}x{height}.png").write_bytes(codec.png(width, height, pixels))
    point["image_encode_ms"] = (time.monotonic() - start) * 1000

    gpu_warm = point["gpu_f64"]["warm_total_ms"]["median"]
    speedup = {}
    if "interpreter_ms" in point:
        speedup["interpreter_over_gpu_f64_matched_source_and_precision"] = \
            point["interpreter_ms"]["median"] / gpu_warm
    if "evaluator_regions_process_ms" in point:
        speedup["evaluator_regions_process_over_gpu_f64"] = \
            point["evaluator_regions_process_ms"]["median"] / gpu_warm
    if "evaluator_plain_process_ms" in point:
        speedup["evaluator_plain_process_over_gpu_f64_different_source_shapes"] = \
            point["evaluator_plain_process_ms"]["median"] / gpu_warm
    point["speedup"] = speedup
    print(f"  GPU f64 warm {gpu_warm:.1f} ms; speedups {json.dumps(speedup)}", flush=True)
    cache.write_text(json.dumps(dict(settings=settings, point=point), indent=2) + "\n")
    return point


def fmt_spread(s, scale=1.0):
    return f"{s['median'] * scale:.1f} ({s['low'] * scale:.1f}..{s['high'] * scale:.1f})"


def cell(point, key):
    return fmt_spread(point[key]) if key in point else "not run (capped)"


def speed_cell(point, key):
    return f"{point['speedup'][key]:.1f}x" if key in point.get("speedup", {}) else "-"


def render_report(evidence):
    e = evidence
    env = e["environment"]
    lines = [
        "# Ray-tracing benchmark: logo scene, CPU versus RTX 5060 Ti",
        "",
        f"Measured {e['date']}. The GPU runs the regions logo program (the",
        "scalar channel adapter traces each pixel three times). The matched",
        "CPU baselines run that exact source: the pinned evaluator (about",
        "1.3 seconds a pixel on it, so tiny sizes only) and the XIR",
        "interpreter (compiled Rust, one thread, f64). The plain-source",
        "evaluator rows run the production full-frame program, which traces",
        "each pixel once, so its comparison against the GPU is biased",
        "against the GPU and is labeled with its different source shape.",
        "One sample per pixel, angle 0, seed 1. Raw pixels were verified",
        "before every timing (see Correctness). Medians with min..max",
        "spread; speedup is CPU median / GPU median, slowdowns included.",
        "",
        "## Environment",
        "",
        f"- CPU: {env['cpu']} ({env['cpu_threads']} hardware threads; the XIR",
        "  interpreter uses one thread); both CPU implementations are f64",
        f"- GPU: {env['gpu']}",
        f"- NVIDIA driver: {env['nvidia']}",
        f"- Platform: {env['platform']}",
        f"- Pins: X_eTaL `{env['xetal'][:9]}`, libraries `{env['libraries'][:9]}`",
        f"- Warm repeats per GPU point: {e['repeats']} (after one cold repeat);",
        "  CPU points: up to 3 process repeats, interpreter repeats as shown",
        "",
        "## Wall time, milliseconds (median, min..max)",
        "",
        "| Resolution | Evaluator, regions source (process) | Interpreter, regions source (render) | Evaluator, plain source (process) | GPU f64 warm | GPU f32 warm |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for p in e["points"]:
        lines.append(
            f"| {p['width']}x{p['height']} | {cell(p, 'evaluator_regions_process_ms')} "
            f"| {cell(p, 'interpreter_ms')} | {cell(p, 'evaluator_plain_process_ms')} "
            f"| {fmt_spread(p['gpu_f64']['warm_total_ms'])} | {fmt_spread(p['gpu_f32']['warm_total_ms'])} |")
    lines += [
        "",
        "## Speedup (CPU median / GPU f64 warm median)",
        "",
        "| Resolution | Interpreter vs GPU (matched source and f64) | Evaluator regions vs GPU (matched source, process wall) | Evaluator plain vs GPU (different source shapes) |",
        "| --- | --- | --- | --- |",
    ]
    for p in e["points"]:
        lines.append(
            f"| {p['width']}x{p['height']} "
            f"| {speed_cell(p, 'interpreter_over_gpu_f64_matched_source_and_precision')} "
            f"| {speed_cell(p, 'evaluator_regions_process_over_gpu_f64')} "
            f"| {speed_cell(p, 'evaluator_plain_process_over_gpu_f64_different_source_shapes')} |")
    lines += [
        "",
        "Evaluator columns are whole-process wall time (load, parse,",
        "evaluate, print); the interpreter column is render wall after one",
        "load/lower; GPU columns are resident warm repeats. The plain",
        "column's program traces each pixel once while the GPU program",
        "traces it three times, so that speedup understates the GPU.",
        "",
        "## GPU phase breakdown, milliseconds",
        "",
        "| Resolution | Width | Cold setup | Cold upload | Warm kernels (device events) | Warm launches (host) | Warm readback | Warm total |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for p in e["points"]:
        for name in ("f64", "f32"):
            g = p[f"gpu_{name}"]
            lines.append(
                f"| {p['width']}x{p['height']} | {name} | {g['cold_setup_ms']:.0f} | {g['cold_upload_ms']:.1f} "
                f"| {fmt_spread(g['warm_kernels_ms'])} | {fmt_spread(g['warm_launches_ms'])} "
                f"| {fmt_spread(g['warm_download_ms'])} | {fmt_spread(g['warm_total_ms'])} |")
    lines += [
        "",
        "Host image encoding (PNG and TIFF from the f64 display array) is",
        "excluded from every render time above:",
        "",
        "| Resolution | Image encode (host) |",
        "| --- | --- |",
    ]
    for p in e["points"]:
        lines.append(f"| {p['width']}x{p['height']} | {p['image_encode_ms']:.1f} ms |")
    lines += [
        "",
        "## Correctness (checked before timing, worst relative error)",
        "",
        "| Resolution | f32 tie flips (beyond 1e-4, must be under 0.1%) | GPU f64 vs interpreter (1e-12) | Interpreter vs evaluator (1e-12) | GPU display vs plain evaluator (1e-9) |",
        "| --- | --- | --- | --- | --- |",
    ]
    for p in e["points"]:
        c = p["correctness"]
        def got(key):
            return f"{c[key]:.2e}" if key in c else "-"
        f32 = c["gpu_f32_vs_f64_linear"]
        lines.append(
            f"| {p['width']}x{p['height']} | {f32['beyond_bulk']} of {f32['elements']} "
            f"| {got('gpu_f64_vs_interpreter_linear')} | {got('interpreter_vs_evaluator_linear')} "
            f"| {got('gpu_f64_display_vs_plain_evaluator')} |")
    lines += [
        "",
        "The reference cascades by cost: the evaluator is the specification",
        "where it runs; above its cap the interpreter (itself checked",
        "against the evaluator at the smaller sizes) carries the f64",
        "reference; the plain-source evaluator display checks the GPU",
        "display through the largest size it runs; f32 is always checked",
        "against f64, where a flipped element is a visibility tie at a",
        "silhouette or shadow edge resolved differently in f32 (the rest",
        "agree within 1e-4). The one-work-item retained region kernel (VizForge's",
        "ask VG4, the execution-granularity work in",
        "[ray-performance](ray-performance.md)) bounds the warm GPU times;",
        "these are honest measurements of today's serial-over-rays kernels,",
        "not of a parallel tracer.",
        "",
        "Reproduce with `just ray-bench-run`; the raw evidence is",
        "[docs/evidence/rtx5060-ray-bench.json](evidence/rtx5060-ray-bench.json)",
        "and `just ray-bench-check` verifies this report against it.",
        "",
    ]
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="opencl:0")
    p.add_argument("--resolutions", default="16x8,32x16,160x64,320x128,640x256,1280x512")
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--evaluator-max-pixels", type=int, default=16 * 8,
                   help="regions-source evaluator cap (about 1.3 s a pixel)")
    p.add_argument("--interpreter-max-pixels", type=int, default=160 * 64)
    p.add_argument("--interpreter-repeats", type=int, default=2)
    p.add_argument("--plain-max-pixels", type=int, default=640 * 256,
                   help="plain-source evaluator cap (about 3.4 ms a pixel)")
    p.add_argument("--output", type=Path, default=ROOT / "work/ray-bench")
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    if a.check:
        evidence = json.loads(EVIDENCE.read_text())
        expected = render_report(evidence)
        if REPORT.read_text() != expected:
            raise SystemExit("ray-bench: docs/rtx5060-ray-bench.md does not match the evidence")
        for point in evidence["points"]:
            c = point["correctness"]
            assert c["gpu_f32_vs_f64_linear"]["flip_fraction"] <= F32_FLIP_FRACTION
            for key, tolerance in (("gpu_f64_vs_interpreter_linear", 1e-12),
                                   ("interpreter_vs_evaluator_linear", 1e-12),
                                   ("gpu_f64_display_vs_plain_evaluator", 1e-9)):
                assert key not in c or c[key] <= tolerance, key
        print(f"ray-bench: report matches evidence ({len(evidence['points'])} points, "
              f"{evidence['repeats']} warm repeats)")
        return
    if a.repeats < 2:
        p.error("at least 2 repeats required for a spread")
    out_dir = a.output.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    tool = ROOT / "target/release/xetal-gpu"
    libraries = Path(subprocess.check_output([str(ROOT / "scripts/xetal-libraries.sh")], text=True).strip())
    env = dict(os.environ, XETAL_PATH=":".join(str(p) for p in sorted(libraries.glob("libs/*/src"))))
    points = []
    for res in a.resolutions.split(","):
        width, height = (int(v) for v in res.lower().split("x"))
        points.append(bench_resolution(width, height, a, env, tool, out_dir))
    evidence = dict(date=time.strftime("%Y-%m-%d"), scene="logo",
                    samples_per_pixel=1, angle_radians=0.0, repeats=a.repeats,
                    device=a.device, evaluator_max_pixels=a.evaluator_max_pixels,
                    interpreter_max_pixels=a.interpreter_max_pixels,
                    plain_max_pixels=a.plain_max_pixels,
                    environment=environment(tool), points=points)
    EVIDENCE.parent.mkdir(parents=True, exist_ok=True)
    EVIDENCE.write_text(json.dumps(evidence, indent=2) + "\n")
    REPORT.write_text(render_report(evidence))
    print(f"Ready: {REPORT} and {EVIDENCE}", flush=True)


if __name__ == "__main__":
    main()
