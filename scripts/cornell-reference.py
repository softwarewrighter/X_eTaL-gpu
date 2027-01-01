#!/usr/bin/env python3
"""Derive and render the matched-transport pbrt reference for the Cornell
benchmark from the vendored CC0 source scene.

The derived scene (site-assets/ray/cornell/reference.pbrt) differs from the
source (site-assets/ray/cornell/source/scene-v4.pbrt) only in these
documented ways; everything else is verbatim:

- path integrator depth 1: first hit plus direct lighting only.
- stratified one-sample deterministic sampler and a box filter of radius
  0.5: exactly one ray through each pixel center, no cross-pixel filtering.
- gbuffer film in world coordinates at full float precision, recording
  first-hit position and normal channels beside RGB.
- The area light declaration is removed; its quad stays as black geometry.
  A point light stands at the emitter centroid, 0.02 below the quad, with
  radiant intensity L times the quad area. RayTrace shades point lights
  only; the substitution is applied identically on both sides and declared
  in the published feature manifest.

With --render it also runs pbrt and imgtool (work/pbrt-v4, Apache-2.0) and
writes the reference EXR and the rgb/position/normal channel PFMs that
scripts/ray-cornell.py compares against. Without a local pbrt build the
derivation alone still verifies the committed reference.pbrt.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parent.parent
ASSETS = ROOT / "site-assets/ray/cornell"


def derive(text, res):
    light = re.search(r"AttributeBegin(.*?)AttributeEnd", text, re.S).group(1)
    radiance = [float(v) for v in re.search(r'"rgb L" \[(.*?)\]', light).group(1).split()]
    points = [float(v) for v in re.search(r'"point3 P" \[(.*?)\]', light, re.S).group(1).split()]
    quad = [points[i:i + 3] for i in range(0, len(points), 3)]
    cx = sum(p[0] for p in quad) / 4
    cz = sum(p[2] for p in quad) / 4
    cy = quad[0][1]
    area = abs(quad[1][0] - quad[0][0]) * abs(quad[3][2] - quad[0][2])
    intensity = [c * area for c in radiance]
    drop = 0.02

    head, world = text.split("WorldBegin")
    head = re.sub(r'Integrator "path"\s*"integer maxdepth" \[ \d+ \]',
                  'Integrator "path"\n    "integer maxdepth" [ 1 ]', head)
    head = re.sub(r'Sampler "sobol"\s*"integer pixelsamples" \[ \d+ \]',
                  'Sampler "stratified"\n    "integer xsamples" [ 1 ]\n'
                  '    "integer ysamples" [ 1 ]\n    "bool jitter" [ false ]', head)
    head = re.sub(r'PixelFilter "triangle"\s*"float xradius" \[ 1 \]\s*"float yradius" \[ 1 \]',
                  'PixelFilter "box"\n    "float xradius" [ 0.5 ]\n    "float yradius" [ 0.5 ]', head)
    head = re.sub(r'Film "rgb"\s*"string filename" \[ "cornell-box.png" \]\s*'
                  r'"integer yresolution" \[ \d+ \]\s*"integer xresolution" \[ \d+ \]',
                  f'Film "gbuffer"\n    "string filename" [ "cornell-reference.exr" ]\n'
                  f'    "string coordinatesystem" [ "world" ]\n    "bool savefp16" [ false ]\n'
                  f'    "integer yresolution" [ {res} ]\n    "integer xresolution" [ {res} ]', head)
    world = re.sub(r'AttributeBegin\s*AreaLightSource "diffuse"\s*"rgb L" \[ [^\]]*\]',
                   "AttributeBegin", world)
    world = world.rstrip() + (
        f'\nLightSource "point"\n    "rgb I" [ {intensity[0]:.6f} {intensity[1]:.6f} {intensity[2]:.6f} ]\n'
        f'    "point3 from" [ {cx:.6f} {cy - drop:.6f} {cz:.6f} ]\n')
    return head + "WorldBegin" + world


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--resolution", type=int, default=256)
    p.add_argument("--render", action="store_true",
                   help="render with work/pbrt-v4 and extract the channel PFMs")
    p.add_argument("--check", action="store_true",
                   help="verify the committed reference.pbrt matches the derivation")
    a = p.parse_args()
    source = (ASSETS / "source/scene-v4.pbrt").read_text()
    derived = derive(source, a.resolution)
    target = ASSETS / "reference.pbrt"
    if a.check:
        if target.read_text() != derived:
            raise SystemExit("reference.pbrt does not match the derivation from the vendored source")
        print("reference.pbrt matches the derivation")
        return
    target.write_text(derived)
    print(f"derived {target} at {a.resolution}x{a.resolution}")
    if not a.render:
        return
    pbrt = ROOT / "work/pbrt-v4/build/pbrt"
    imgtool = ROOT / "work/pbrt-v4/build/imgtool"
    if not pbrt.is_file():
        raise SystemExit("work/pbrt-v4/build/pbrt not found; clone and build pbrt-v4 "
                         "(Apache-2.0) under work/ to re-render the reference")
    out = ASSETS / "reference"
    out.mkdir(parents=True, exist_ok=True)
    subprocess.run([str(pbrt), "--nthreads", "8", "--seed", "0", str(target)],
                   cwd=out, check=True)
    exr = out / "cornell-reference.exr"
    for channels, name in [("R,G,B", "rgb"), ("P.X,P.Y,P.Z", "position"), ("N.X,N.Y,N.Z", "normal")]:
        subprocess.run([str(imgtool), "convert", "--channels", channels,
                        "--outfile", str(out / f"{name}.pfm"), str(exr)], check=True)
    version = subprocess.run(["git", "-C", str(ROOT / "work/pbrt-v4"), "rev-parse", "HEAD"],
                             capture_output=True, text=True)
    info = dict(pbrt_commit=version.stdout.strip() or "unknown",
                exr_sha256=hashlib.sha256(exr.read_bytes()).hexdigest(),
                resolution=a.resolution)
    (out / "render.json").write_text(json.dumps(info, indent=2) + "\n")
    print(f"rendered {exr} and channel PFMs with pbrt {info['pbrt_commit'][:9]}")


if __name__ == "__main__":
    main()
