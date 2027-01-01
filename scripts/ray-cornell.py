#!/usr/bin/env python3
"""Render the Cornell benchmark channels on CPU and GPU and compare both
against the committed pbrt reference; optionally stage the gallery entry.

The scene is examples/ray/cornell.xtl, converted from Benedikt Bitterli's
CC0 Cornell Box (site-assets/ray/cornell/source/). The pinned evaluator is
the specification; the GPU must reproduce it. The pbrt reference channels
are committed PFMs rendered by scripts/cornell-reference.py. Geometry,
normals, depth and shadow classification are compared under matched
transport. RGB is also compared, with the documented systematic spectral
difference: pbrt renders spectrally, this renderer shades in RGB.
"""
import argparse
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
import struct
import subprocess
import time
import zipfile

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("ray_codec", ROOT / "scripts/ray-render-cpu.py")
codec = importlib.util.module_from_spec(spec)
spec.loader.exec_module(codec)

EYE = (0.0, 1.0, 6.8)
CHANNELS = ("objectids", "ids", "hits", "normals", "linear", "display")
# The comparison budgets the committed entry must meet (docs/cornell-benchmark.md).
# CPU/GPU budgets are per float width: f64 reproduces the evaluator to
# round-off; f32 may flip silhouette and shared-edge ties.
CPU_GPU_BUDGETS = dict(
    f64=dict(id_agreement=0.999, channel_relative=1e-12),
    f32=dict(id_agreement=0.995, channel_relative=1e-5),
)
BUDGETS = dict(
    reference_coverage_agreement=0.999,
    reference_depth_relative=5e-5,
    reference_normal_cosine=0.99999,
    reference_shadow_flips=10,
    reference_rgb_mean_relative=0.08,
    reference_rgb_max_relative=0.2,
)


def parse_channels(text):
    """Parse labeled channel sections from evaluator or device output."""
    out, key = {}, None
    for line in text.splitlines():
        head, sep, rest = line.partition(":")
        if sep and head in CHANNELS:
            key = head
            out[key] = rest.split()
        elif key and line.strip():
            out[key] += line.split()
    missing = [name for name in CHANNELS if name not in out]
    if missing:
        raise ValueError(f"output is missing channels: {missing}")
    return out


def read_pfm(path):
    """Minimal PFM reader (color 'PF'); returns width, height, top-down floats."""
    with open(path, "rb") as f:
        if f.readline().strip() != b"PF":
            raise ValueError(f"{path}: not a color PFM")
        w, h = map(int, f.readline().split())
        scale = float(f.readline())
        fmt = "<" if scale < 0 else ">"
        data = struct.unpack(f"{fmt}{w * h * 3}f", f.read(w * h * 3 * 4))
    rows = [data[y * w * 3:(y + 1) * w * 3] for y in range(h)]
    rows.reverse()  # PFM rows are bottom-up
    return w, h, [v for row in rows for v in row]


def prepare(width, height):
    source = (ROOT / "examples/ray/cornell.xtl").read_text()
    lines = []
    for line in source.splitlines():
        if line.startswith("width := "):
            line = f"width := {width}"
        elif line.startswith("height := "):
            line = f"height := {height}"
        lines.append(line)
    return "\n".join(lines) + "\n"


def invoke(command, env):
    result = subprocess.run(command, env=env, text=True, capture_output=True)
    if result.returncode:
        raise RuntimeError(f"{command[0]} failed:\n{result.stderr[-2000:]}")
    return result


def floats(values):
    return [float(v) for v in values]


def compare_cpu_gpu(cpu, gpu, count, budget):
    """The evaluator is the specification; the device must reproduce it."""
    if cpu["objectids"] != gpu["objectids"]:
        raise ValueError("static object IDs differ between evaluator and device")
    ids_cpu = [int(v) for v in cpu["ids"]]
    ids_gpu = [int(v) for v in gpu["ids"]]
    agree = [k for k in range(count) if ids_cpu[k] == ids_gpu[k]]
    agreement = len(agree) / count
    worst = {}
    for name in ("hits", "normals", "linear", "display"):
        a, b = floats(cpu[name]), floats(gpu[name])
        w = 0.0
        for k in agree:
            for c in range(3):
                w = max(w, abs(a[3 * k + c] - b[3 * k + c]) / (1 + abs(a[3 * k + c])))
        worst[name] = w
    if agreement < budget["id_agreement"]:
        raise ValueError(f"CPU/GPU nearest-hit agreement {agreement} below budget")
    over = {n: w for n, w in worst.items() if w > budget["channel_relative"]}
    if over:
        raise ValueError(f"CPU/GPU channels beyond {budget['channel_relative']}: {over}")
    return dict(id_agreement=agreement, id_mismatches=count - len(agree),
                worst_relative_on_agreeing_pixels=worst)


def compare_reference(cpu, width, height, reference_dir):
    """Compare evaluator channels with the committed pbrt reference PFMs."""
    count = width * height
    ids = [int(v) for v in cpu["ids"]]
    hits = floats(cpu["hits"])
    normals = floats(cpu["normals"])
    linear = floats(cpu["linear"])
    rw, rh, rgb_ref = read_pfm(reference_dir / "rgb.pfm")
    _, _, p_ref = read_pfm(reference_dir / "position.pfm")
    _, _, n_ref = read_pfm(reference_dir / "normal.pfm")
    if (rw, rh) != (width, height):
        raise ValueError(f"reference is {rw}x{rh}, render is {width}x{height}")

    def ref_hit(k):
        return any(n_ref[3 * k + c] != 0 for c in range(3))

    both = [k for k in range(count) if (ids[k] != 0) == ref_hit(k)]
    coverage = len(both) / count

    def interior(k):
        x, y = k % width, k // width
        return all(ids[(y + dy) * width + (x + dx)] == ids[k]
                   for dx in (-1, 0, 1) for dy in (-1, 0, 1)
                   if 0 <= x + dx < width and 0 <= y + dy < height)

    inner = [k for k in both if ids[k] != 0 and interior(k)]
    depth_worst = 0.0
    normal_min = 1.0
    for k in inner:
        d = math.dist(p_ref[3 * k:3 * k + 3], EYE)
        depth_worst = max(depth_worst, abs(hits[3 * k] - d) / d)
        a, b = normals[3 * k:3 * k + 3], n_ref[3 * k:3 * k + 3]
        la = math.sqrt(sum(v * v for v in a))
        lb = math.sqrt(sum(v * v for v in b))
        normal_min = min(normal_min, abs(sum(x * y for x, y in zip(a, b)) / (la * lb)))
    lit = flips = 0
    rgb_sum = rgb_max = 0.0
    for k in inner:
        ours_lit = max(linear[3 * k:3 * k + 3]) > 1e-3
        refs_lit = max(rgb_ref[3 * k:3 * k + 3]) > 1e-3
        if ours_lit != refs_lit:
            flips += 1
        elif ours_lit:
            lit += 1
            e = max(abs(x - y) / (1 + abs(y))
                    for x, y in zip(linear[3 * k:3 * k + 3], rgb_ref[3 * k:3 * k + 3]))
            rgb_sum += e
            rgb_max = max(rgb_max, e)
    result = dict(coverage_agreement=coverage,
                  coverage_mismatches=count - len(both),
                  interior_pixels=len(inner),
                  depth_worst_relative=depth_worst,
                  normal_worst_absolute_cosine=normal_min,
                  shadow_classification_flips=flips,
                  lit_interior_pixels=lit,
                  rgb_mean_relative=rgb_sum / max(lit, 1),
                  rgb_max_relative=rgb_max)
    failures = []
    if coverage < BUDGETS["reference_coverage_agreement"]:
        failures.append(f"coverage {coverage}")
    if depth_worst > BUDGETS["reference_depth_relative"]:
        failures.append(f"depth {depth_worst}")
    if normal_min < BUDGETS["reference_normal_cosine"]:
        failures.append(f"normals {normal_min}")
    if flips > BUDGETS["reference_shadow_flips"]:
        failures.append(f"shadow flips {flips}")
    if result["rgb_mean_relative"] > BUDGETS["reference_rgb_mean_relative"]:
        failures.append(f"rgb mean {result['rgb_mean_relative']}")
    if rgb_max > BUDGETS["reference_rgb_max_relative"]:
        failures.append(f"rgb max {rgb_max}")
    if failures:
        raise ValueError("reference comparison beyond budget: " + "; ".join(failures))
    return result


def depth_gray(ids, hits, count):
    """Depth as display RGB: near bright, far dark, miss black."""
    ds = [hits[3 * k] for k in range(count) if ids[k] != 0]
    lo, hi = min(ds), max(ds)
    span = (hi - lo) or 1.0
    values = []
    for k in range(count):
        g = 1 - (hits[3 * k] - lo) / span if ids[k] != 0 else 0.0
        values += [g, g, g]
    return " ".join(f"{v:.6f}" for v in values)


def normal_rgb(ids, normals, count):
    """Normals as display RGB, the usual (n+1)/2 encoding; miss black."""
    values = []
    for k in range(count):
        if ids[k] != 0:
            values += [(normals[3 * k + c] + 1) / 2 for c in range(3)]
        else:
            values += [0.0, 0.0, 0.0]
    return " ".join(f"{max(0.0, min(1.0, v)):.6f}" for v in values)


def srgb(linear):
    """The sRGB transfer for the reference display image, clamped at 1."""
    out = []
    for v in linear:
        v = max(0.0, min(1.0, v))
        out.append(12.92 * v if v <= 0.0031308 else 1.055 * v ** (1 / 2.4) - 0.055)
    return " ".join(f"{v:.6f}" for v in out)


def write_images(prefix, display_text, width, height):
    pixels = codec.rgb8(display_text, width, height)
    codec.write_tiff(Path(f"{prefix}.tif"), width, height, pixels)
    Path(f"{prefix}.png").write_bytes(codec.png(width, height, pixels))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--width", type=int, default=256)
    p.add_argument("--height", type=int, default=256)
    p.add_argument("--device", default="opencl:0")
    p.add_argument("--float", choices=["f32", "f64", "both"], default="both",
                   help="both runs f64 (the primary validated images) then f32")
    p.add_argument("--repeat", type=int, default=2)
    p.add_argument("--output", type=Path, default=ROOT / "work/cornell-render/cornell")
    p.add_argument("--stage", action="store_true",
                   help="copy the validated results into site-assets/ray/cornell")
    a = p.parse_args()
    if a.width < 16 or a.height < 16:
        p.error("at least 16x16 required")
    count = a.width * a.height
    assets = ROOT / "site-assets/ray/cornell"
    reference_dir = assets / "reference"
    libraries = Path(subprocess.check_output([str(ROOT / "scripts/xetal-libraries.sh")], text=True).strip())
    env = dict(os.environ, XETAL_PATH=":".join(str(p) for p in sorted(libraries.glob("libs/*/src"))))
    out = a.output.resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    source = prepare(a.width, a.height)
    src = out.with_suffix(".xtl")
    src.write_text(source)

    print(f"Cornell {a.width}x{a.height}: pinned evaluator (the specification)", flush=True)
    start = time.monotonic()
    evaluated = invoke([str(ROOT / "bin/xetal"), "run", "--seed", "1", "--ascii", str(src)], env)
    cpu_seconds = time.monotonic() - start
    cpu = parse_channels(evaluated.stdout)
    (out.parent / "cpu.out").write_text(evaluated.stdout)

    tool = ROOT / "target/release/xetal-gpu"
    widths = ["f64", "f32"] if a.float == "both" else [a.float]
    gpu = None
    cpu_gpu = {}
    gpu_seconds = {}
    timings = {}
    for width in widths:
        print(f"Cornell {a.width}x{a.height}: {a.device} {width}, {a.repeat} repeats", flush=True)
        start = time.monotonic()
        run = invoke([str(tool), "run", str(src), "--device", a.device, "--float", width,
                      "--time", "--repeat", str(a.repeat)], env)
        gpu_seconds[width] = time.monotonic() - start
        channels = parse_channels(run.stdout)
        (out.parent / f"gpu-{width}.out").write_text(run.stdout)
        (out.parent / f"gpu-{width}.timings").write_text(run.stderr)
        timings[width] = run.stderr.splitlines()
        for name in CHANNELS:
            want = len(cpu[name])
            if len(channels[name]) != want:
                raise ValueError(f"device {width} {name}: {len(channels[name])} values, wanted {want}")
        cpu_gpu[width] = compare_cpu_gpu(cpu, channels, count, CPU_GPU_BUDGETS[width])
        print(f"CPU/GPU {width}: {json.dumps(cpu_gpu[width])}", flush=True)
        if gpu is None:
            gpu = channels  # the first width is the primary validated run
    reference = compare_reference(cpu, a.width, a.height, reference_dir)
    print(f"reference: {json.dumps(reference)}", flush=True)

    ids_cpu = [int(v) for v in cpu["ids"]]
    ids_gpu = [int(v) for v in gpu["ids"]]
    write_images(f"{out}-cpu", " ".join(cpu["display"]), a.width, a.height)
    write_images(f"{out}-gpu", " ".join(gpu["display"]), a.width, a.height)
    _, _, rgb_ref = read_pfm(reference_dir / "rgb.pfm")
    write_images(f"{out}-reference", srgb(rgb_ref), a.width, a.height)
    write_images(f"{out}-depth-gpu", depth_gray(ids_gpu, floats(gpu["hits"]), count), a.width, a.height)
    write_images(f"{out}-normals-gpu", normal_rgb(ids_gpu, floats(gpu["normals"]), count), a.width, a.height)
    _, _, p_ref = read_pfm(reference_dir / "position.pfm")
    _, _, n_ref = read_pfm(reference_dir / "normal.pfm")
    ref_ids = [1 if any(n_ref[3 * k + c] != 0 for c in range(3)) else 0 for k in range(count)]
    ref_hits = []
    for k in range(count):
        ref_hits += [math.dist(p_ref[3 * k:3 * k + 3], EYE) if ref_ids[k] else 0.0, 0.0, 0.0]
    write_images(f"{out}-depth-reference", depth_gray(ref_ids, ref_hits, count), a.width, a.height)
    write_images(f"{out}-normals-reference", normal_rgb(ref_ids, n_ref, count), a.width, a.height)

    manifest = dict(
        scene="cornell",
        width=a.width, height=a.height,
        float_widths=widths, primary_float=widths[0],
        backend=a.device, repeats=a.repeat,
        samples_per_pixel=1,
        camera=dict(eye=list(EYE), target=[0, 1, 0], up=[0, 1, 0],
                    fov_radians=0.3403392041388943, fov_source="19.5 degrees in the source scene"),
        source_sha256=hashlib.sha256(source.encode()).hexdigest(),
        renderer_binary_sha256=hashlib.sha256(tool.read_bytes()).hexdigest(),
        xetal=(ROOT / "XETAL_COMMIT").read_text().strip(),
        libraries=(ROOT / "XETAL_LIBRARIES_COMMIT").read_text().strip(),
        cpu_process_seconds=cpu_seconds,
        gpu_process_seconds=gpu_seconds,
        timings=timings,
        cpu_gpu=cpu_gpu,
        reference=reference,
        budgets=dict(reference=BUDGETS, cpu_gpu=CPU_GPU_BUDGETS),
        provenance=json.loads((assets / "provenance.json").read_text()),
        transport="Matched direct transport: one primary ray per pixel center, "
                  "point light, Lambertian albedo times intensity times cosine over "
                  "pi times distance squared, hard binary shadows, no ambient, no "
                  "indirect illumination. No Cornell color bleeding is claimed.",
        rgb_note="pbrt renders spectrally (RGB reflectance is lifted to a spectrum "
                 "and sensed back to RGB); this renderer shades in RGB. The RGB "
                 "difference is systematic and bounded by the committed budgets; "
                 "geometry, normals, depth and shadow classification are the "
                 "benchmark channels.",
    )
    out.with_suffix(".json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Ready: {out}-gpu.png and channel images", flush=True)

    if a.stage:
        stage(out, src, assets, manifest)
        print(f"Staged: {assets}", flush=True)


def stage(out, src, assets, manifest):
    assets.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, assets / "scene.xtl")
    for stem, name in [("-gpu", "still"), ("-cpu", "cpu"), ("-reference", "reference-still"),
                       ("-depth-gpu", "depth-gpu"), ("-depth-reference", "depth-reference"),
                       ("-normals-gpu", "normals-gpu"), ("-normals-reference", "normals-reference")]:
        for ext in (".png", ".tif"):
            shutil.copy2(f"{out}{stem}{ext}", assets / f"{name}{ext}")
    timing_files = sorted(out.parent.glob("gpu-*.timings"))
    (assets / "timings.txt").write_text(
        "\n".join(f"{t.stem}:\n{t.read_text()}" for t in timing_files))
    with zipfile.ZipFile(assets / "masters.zip", "w", zipfile.ZIP_DEFLATED) as z:
        z.write(src, "cornell.xtl")
        z.write(out.parent / "cpu.out", "cpu.out")
        for raw in sorted(out.parent.glob("gpu-*.out")):
            z.write(raw, raw.name)
        for stem in ("-gpu", "-cpu", "-reference"):
            z.write(f"{out}{stem}.tif", f"{Path(str(out)).name}{stem}.tif")
    (assets / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
