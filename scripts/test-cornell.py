#!/usr/bin/env python3
"""Validate the committed Cornell benchmark entry without a device or pbrt.

Re-derives the reference scene from the vendored CC0 source, re-reads the
committed reference PFMs and the raw channel outputs in masters.zip,
recomputes every comparison, and checks the budgets, hashes and images.
"""
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parent.parent


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


cornell = load("ray_cornell", "scripts/ray-cornell.py")
reference = load("cornell_reference", "scripts/cornell-reference.py")
media = load("ray_media", "scripts/test-ray-media.py")


def close(a, b, what):
    if isinstance(a, dict):
        assert a.keys() == b.keys(), what
        for k in a:
            close(a[k], b[k], f"{what}.{k}")
    elif isinstance(a, float) or isinstance(b, float):
        assert math.isclose(float(a), float(b), rel_tol=1e-9, abs_tol=1e-15), \
            f"{what}: recomputed {a} != recorded {b}"
    else:
        assert a == b, f"{what}: recomputed {a} != recorded {b}"


def check_images(assets, w, h, stem, display_text):
    expected = bytes(int(float(x) * 255 + .5) for x in display_text.split())
    assert media.png_pixels((assets / f"{stem}.png").read_bytes(), w, h) == expected, stem
    assert media.tiff_pixels((assets / f"{stem}.tif").read_bytes(), w, h) == expected, stem


def main():
    assets = ROOT / "site-assets/ray/cornell"
    manifest = json.loads((assets / "manifest.json").read_text())
    w, h = manifest["width"], manifest["height"]
    count = w * h

    # Provenance: the vendored source is what the manifest pins, CC0 stated.
    provenance = json.loads((assets / "provenance.json").read_text())
    scene_bytes = (assets / "source/scene-v4.pbrt").read_bytes()
    assert hashlib.sha256(scene_bytes).hexdigest() == provenance["scene_sha256"]
    assert "CC0" in (assets / "source/LICENSE.txt").read_text()
    assert manifest["provenance"] == provenance
    # The recording pins the commits it was made at; like every recorded
    # entry it stays at them when the repository's live pins move on.
    for key in ("xetal", "libraries"):
        assert len(manifest[key]) == 40
        assert all(c in "0123456789abcdef" for c in manifest[key])

    # The committed derived reference scene matches the derivation.
    derived = reference.derive(scene_bytes.decode(), w)
    assert (assets / "reference.pbrt").read_text() == derived, \
        "reference.pbrt does not match the derivation from the vendored source"

    # The committed program matches the staged source at the staged size.
    source = cornell.prepare(w, h)
    staged = (assets / "scene.xtl").read_text()
    assert staged == source, "scene.xtl does not match examples/ray/cornell.xtl at the staged size"
    assert hashlib.sha256(source.encode()).hexdigest() == manifest["source_sha256"]

    # Raw channel outputs: recompute every comparison and check the budgets.
    with zipfile.ZipFile(assets / "masters.zip") as z:
        assert z.read("cornell.xtl").decode() == source
        cpu = cornell.parse_channels(z.read("cpu.out").decode())
        gpu = {width: cornell.parse_channels(z.read(f"gpu-{width}.out").decode())
               for width in manifest["float_widths"]}
    for width, channels in gpu.items():
        recomputed = cornell.compare_cpu_gpu(cpu, channels, count, cornell.CPU_GPU_BUDGETS[width])
        close(recomputed, manifest["cpu_gpu"][width], f"cpu_gpu.{width}")
    recomputed = cornell.compare_reference(cpu, w, h, assets / "reference")
    close(recomputed, manifest["reference"], "reference")

    # Published images encode exactly the committed channel data.
    primary = gpu[manifest["primary_float"]]
    check_images(assets, w, h, "still", " ".join(primary["display"]))
    check_images(assets, w, h, "cpu", " ".join(cpu["display"]))
    ids_gpu = [int(v) for v in primary["ids"]]
    hits_gpu = [float(v) for v in primary["hits"]]
    normals_gpu = [float(v) for v in primary["normals"]]
    check_images(assets, w, h, "depth-gpu", cornell.depth_gray(ids_gpu, hits_gpu, count))
    check_images(assets, w, h, "normals-gpu", cornell.normal_rgb(ids_gpu, normals_gpu, count))
    _, _, rgb_ref = cornell.read_pfm(assets / "reference/rgb.pfm")
    check_images(assets, w, h, "reference-still", cornell.srgb(rgb_ref))
    _, _, p_ref = cornell.read_pfm(assets / "reference/position.pfm")
    _, _, n_ref = cornell.read_pfm(assets / "reference/normal.pfm")
    ref_ids = [1 if any(n_ref[3 * k + c] != 0 for c in range(3)) else 0 for k in range(count)]
    ref_hits = []
    for k in range(count):
        ref_hits += [math.dist(p_ref[3 * k:3 * k + 3], cornell.EYE) if ref_ids[k] else 0.0, 0.0, 0.0]
    check_images(assets, w, h, "depth-reference", cornell.depth_gray(ref_ids, ref_hits, count))
    check_images(assets, w, h, "normals-reference", cornell.normal_rgb(ref_ids, n_ref, count))

    print(f"cornell benchmark: {w}x{h}, provenance pinned, reference derivation exact, "
          f"recomputed CPU/GPU ({', '.join(manifest['float_widths'])}) and reference "
          f"comparisons match the manifest within budgets, images encode the committed channels")


if __name__ == "__main__":
    main()
