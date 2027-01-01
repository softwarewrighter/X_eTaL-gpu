# Cornell Box benchmark

The test/benchmark entry of the live ray-tracing gallery: a converted,
explicitly licensed Cornell Box, rendered by the same X_eTaL program on
the CPU evaluator and the GPU, and compared channel by channel against
a deterministic pbrt-v4 reference under matched direct transport.

## Source scene and license

The scene is "Cornell Box" by Benedikt Bitterli, from his Rendering
Resources collection, in its pbrt-v4 conversion (conversion credit:
Matt Pharr).

- Source: <https://benedikt-bitterli.me/resources/>
- Download: `https://benedikt-bitterli.me/resources/pbrt-v4/cornell-box.zip`
- License: CC0 1.0 (public domain); the scene's own `LICENSE.txt` is
  vendored beside it
- Vendored copy: `site-assets/ray/cornell/source/scene-v4.pbrt`
- The zip and scene hashes are pinned in
  `site-assets/ray/cornell/provenance.json`

The original Cornell Box data published by Cornell's Program of
Computer Graphics carries no explicit license, so this explicitly
CC0 restatement of the same classic scene is used instead.

## Conversion to Scene declarations

`examples/ray/cornell.xtl` declares the scene with the Scene library's
v2 macro: the five walls and the emitter quad as `floor` rectangles,
the two rotated boxes as axis-aligned `box` solids turned about y by
`sc:r_otateGroup`. The box sizes, centers and angles were recovered
from the source file's vertex arrays (the boxes are exact rectangular
solids in the source); every converted vertex matches the source
within 3.6e-7, which is the float32 noise floor of the source data
itself. The camera is the source camera: eye (0, 1, 6.8) looking at
(0, 1, 0), y up, with the 19.5 degree field of view in radians.

## Matched transport and the light substitution

RayTrace shades point lights only, so the source's area light is
replaced, identically on both sides of the comparison, by a point
light at the emitter centroid, 0.02 below the quad, with radiant
intensity L times the quad area; the emitter quad itself stays in the
geometry with a black (zero reflectance) material, exactly as the
source's light material declares. This substitution is declared here
and in the manifest; nothing is substituted silently.

Both renderers then compute the same direct transport: one primary ray
through each pixel center, Lambertian albedo times intensity times the
incidence cosine over pi times squared distance, and hard binary
shadows. No ambient term, no background, no indirect illumination.

**No full Cornell color bleeding is claimed.** Color bleeding needs
indirect diffuse transport, which the GPU path does not implement yet;
the reference is configured to the same direct-only depth.

## The reference

`scripts/cornell-reference.py` derives
`site-assets/ray/cornell/reference.pbrt` from the vendored source and
documents every difference (integrator depth 1, deterministic
one-sample stratified sampler, box filter of radius 0.5, gbuffer film
in world coordinates, the point light above). pbrt-v4 (Apache-2.0,
built under `work/pbrt-v4`) renders it once; `imgtool` extracts the
RGB, first-hit position and first-hit normal channels as PFM files
committed under `site-assets/ray/cornell/reference/`. The pbrt commit
and EXR hash are recorded in `reference/render.json`.

## Supported-feature manifest

Compared channels, at every pixel:

| Channel | Ours | Reference | Comparison |
| ------- | ---- | --------- | ---------- |
| Geometry/coverage | nearest-hit IDs (`rt:n_earest`) | gbuffer normal nonzero | hit/miss agreement fraction |
| Depth | hit distance t (`rt:h_its`) | distance from eye to gbuffer position | relative error on interior pixels |
| Normals | oriented unit normals (`rt:n_ormals`) | gbuffer geometric normal | absolute cosine on interior pixels |
| Shadows | lit versus shadowed classification of direct RGB | same on reference RGB | classification flips on interior pixels |
| RGB | `rt:s_hade` linear RGB | path depth 1 RGB | relative error on lit interior pixels |

Interior pixels are hit pixels not adjacent to a nearest-hit ID change
(a one-pixel erosion), so ray-versus-edge decisions at silhouettes and
shared edges are reported as coverage, not as channel error. Features
outside this list (area lights and penumbras, indirect illumination,
color bleeding, reflection, refraction, textures, antialiasing) are
not part of the benchmark and are not claimed.

The RGB channel carries one documented systematic difference: pbrt
renders spectrally (RGB reflectances are lifted to spectra and sensed
back to RGB), while this renderer shades in RGB, so their products
differ by a few percent even under identical transport. The committed
budgets bound it; geometry, normals, depth and shadow classification
are the benchmark channels.

## Renders and validation

`scripts/ray-cornell.py` substitutes the resolution into the committed
program, runs the pinned evaluator (the specification), runs the GPU
in f64 and then f32, and enforces the committed budgets:

- f64 device run (the published images): nearest-hit IDs reproduce the
  evaluator, and every Float channel agrees within 1e-12 relative.
- f32 device run: at least 99.5 percent of nearest-hit IDs agree
  (disagreements are silhouette and shared-edge ties), and Float
  channels agree within 1e-5 relative on agreeing pixels.
- Against the reference: coverage agreement at least 99.9 percent,
  interior depth within 5e-5 relative, interior normal cosine at least
  0.99999, at most 10 shadow classification flips, and the documented
  RGB difference within its budget (mean 0.08, maximum 0.2 relative).

The measured values land far inside these budgets; the manifest
records them. `scripts/test-cornell.py` (in the gate) re-derives the
reference scene from the vendored source, re-reads the committed PFMs
and raw channel outputs, recomputes every comparison and checks the
budgets and hashes, without needing a device or a pbrt build.

## Reproducing

```bash
just ray-cornell              # evaluator + GPU renders, comparisons, work/cornell-render/
just ray-cornell-stage        # the same, then stage site-assets/ray/cornell/
just ray-cornell-reference    # re-derive reference.pbrt (add --render with a pbrt build)
just ray-test-cornell         # validate the committed entry (gate; no device needed)
```

The published page shows the side-by-side RGB, depth and normal views,
the backend and settings, and these commands.
