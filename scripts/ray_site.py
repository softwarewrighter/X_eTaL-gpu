"""Build the ray-tracing gallery from curated, actually rendered media."""
import html
import json
import re
from pathlib import Path
import shutil
import ray_pipe_site
import ray_sources

ROOT = Path(__file__).resolve().parent.parent
REPO = "https://github.com/softwarewrighter/X_eTaL-gpu"

GLASS = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 160 64" role="img" aria-label="Planned glass sphere and crystal"><rect width="160" height="64" fill="#202c40"/><path d="M10 55h140" stroke="#667990"/><circle cx="55" cy="32" r="20" fill="none" stroke="#9ccce3" stroke-width="2"/><path d="m105 9 20 23-20 24-20-24zM105 9v47M85 32h40" fill="none" stroke="#9ccce3" stroke-width="2"/></svg>'
BOX = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 160 64" role="img" aria-label="Planned Cornell Box test scene"><rect width="160" height="64" fill="#202c40"/><path d="M34 5h92v53H34z" fill="#a8a8a2"/><path d="M34 5 55 17v29L34 58z" fill="#9c3333"/><path d="m126 5-21 12v29l21 12z" fill="#3c8255"/><path d="m34 58 21-12h50l21 12" fill="#d0cec4"/><path d="M64 3h32v5H64z" fill="#fff3c2"/><path d="M63 45V28h15v17zm25 0V22h13v23z" fill="#dfded5"/></svg>'


def benchmark_card():
    if (ROOT / "site-assets/ray/cornell/manifest.json").is_file():
        return ('<a class="card" href="ray-tracing/#benchmark"><img src="ray-tracing/media/cornell/still.png" '
                'width="160" height="64" style="object-fit:cover" alt="Cornell Box rendered on the GPU">'
                '<h3>Test / benchmark scene</h3><p>Cornell Box vs pbrt-v4 reference &middot; matched direct transport</p></a>')
    return (f'<a class="card" href="ray-tracing/#benchmark">{BOX}<h3>Test / benchmark scene</h3>'
            '<p>Planned &middot; Cornell Box reference comparison</p></a>')


def benchmark_section(out):
    bench_dir = ROOT / "site-assets/ray/cornell"
    if not (bench_dir / "manifest.json").is_file():
        return ""
    m = json.loads((bench_dir / "manifest.json").read_text())
    shutil.copytree(bench_dir, out / "media/cornell", dirs_exist_ok=True)
    r = m["reference"]
    f64 = m["cpu_gpu"]["f64"]
    f32 = m["cpu_gpu"]["f32"]
    timing = next(line for line in m["timings"]["f64"] if line.startswith("repeat 2 time:"))
    device_ms = float(re.search(r"kernels ([0-9.]+) ms", timing)[1])
    prov = m["provenance"]
    pairs = "".join(
        f'<div class="pair"><figure><img src="media/cornell/{ours}.png" width="{m["width"]}" height="{m["height"]}" '
        f'alt="{html.escape(label)}, X_eTaL on the GPU"><figcaption><strong>X_eTaL GPU</strong> &middot; {html.escape(label)}</figcaption></figure>'
        f'<figure><img src="media/cornell/{ref}.png" width="{m["width"]}" height="{m["height"]}" '
        f'alt="{html.escape(label)}, pbrt-v4 reference"><figcaption><strong>pbrt-v4 reference</strong> &middot; {html.escape(label)}</figcaption></figure></div>'
        for ours, ref, label in [("still", "reference-still", "direct light and hard shadows (sRGB)"),
                                 ("depth-gpu", "depth-reference", "depth (near bright)"),
                                 ("normals-gpu", "normals-reference", "geometric normals")])
    sources = ray_sources.panel(
        "cornell", "media/cornell", "examples/ray/cornell.xtl",
        [("scene.xtl", "Recorded benchmark program (X_eTaL)"),
         ("reference.pbrt", "Derived pbrt reference scene"),
         ("source/scene-v4.pbrt", "CC0 source scene (Bitterli)")],
        "scripts/ray-cornell.py", ["Scene", "RayTrace", "Vector3"])
    return f'''<section id="benchmark" aria-labelledby="benchmark-title">
<span class="badge">Cornell Box vs pbrt-v4 reference</span>
<h2 id="benchmark-title">Test / benchmark scene</h2>
<p>{html.escape(prov["scene"])} (CC0), converted to Scene declarations and rendered
{m["width"]} &times; {m["height"]} by the same X_eTaL program on the CPU evaluator and on
{html.escape(m["backend"])} ({device_ms:.0f} ms device work in f64 on the resident repeat).
The pbrt-v4 reference uses matched direct transport: one ray per pixel center, the
source's area light as a point light at its centroid on both sides, hard shadows, no
indirect illumination. <strong>No Cornell color bleeding is claimed</strong>; that needs
indirect diffuse transport.</p>
{pairs}
<p>Measured: coverage agreement {r["coverage_agreement"]*100:.2f}% ({r["coverage_mismatches"]} silhouette pixels);
interior depth within {r["depth_worst_relative"]:.1e} relative; interior normal cosine at least
{r["normal_worst_absolute_cosine"]:.6f}; {r["shadow_classification_flips"]} shadow classification flips.
The GPU reproduces the evaluator exactly in f64 ({f64["id_mismatches"]} nearest-hit mismatches,
Float channels within 1e-12); in f32, {f32["id_mismatches"]} of {m["width"]*m["height"]}
nearest-hit IDs flip at silhouette and shared-edge ties. RGB differs systematically because pbrt
renders spectrally while this renderer shades in RGB: mean {r["rgb_mean_relative"]*100:.1f}%,
maximum {r["rgb_max_relative"]*100:.1f}% relative on lit interior pixels.</p>
<div class="links"><a href="media/cornell/still.png">GPU PNG</a><a href="media/cornell/reference-still.png">Reference PNG</a><a href="media/cornell/still.tif" download>GPU TIFF</a><a href="media/cornell/masters.zip" download>Masters, raw channels and source</a><a href="media/cornell/manifest.json">Settings, metrics and budgets</a><a href="media/cornell/provenance.json">Scene provenance</a><a href="@@REPO@@/blob/main/docs/cornell-benchmark.md">Benchmark documentation</a></div>
<p class="muted">Reproduce with <code>just ray-cornell</code> (renders and comparisons) and
<code>just ray-cornell-reference --render</code> (the pbrt reference; Apache-2.0 pbrt-v4 built
under <code>work/pbrt-v4</code>). <code>just ray-test-cornell</code> revalidates the committed
entry from the vendored source, reference channels and raw outputs alone.</p>
{sources}</section>'''


def cards():
    still_manifest = ROOT / "site-assets/ray/logo-still/manifest.json"
    high = still_manifest.is_file()
    poster = "logo-still/still.png" if high else "logo/poster.png"
    label = f"Native {json.loads(still_manifest.read_text())['width']}-pixel CPU still + preview video" if high else "CPU animation &middot; first low-resolution preview"
    if (ROOT / "site-assets/ray/logo-gpu/manifest.json").is_file():
        poster = "logo-gpu/still.png"
        label = "Native 1280-pixel RTX still + CPU preview video"
    pipe_card, pipe_dialog = ray_pipe_site.card()
    glass_image = '<img src="ray-tracing/media/glass-rtx/still.png" alt="Native glass transport preview with sampling artifacts">' if (ROOT / "site-assets/ray/glass-rtx/still.png").is_file() else GLASS
    glass_label = "Native RTX transport preview; sampling artifacts remain" if glass_image != GLASS else "Planned &middot; transparent scene in development"
    return f'''<section id="ray-tracing" aria-labelledby="ray-title">
<h2 id="ray-title">Ray tracing</h2>
<p class="cap">Recorded X_eTaL renders. Open a thumbnail for demos, videos, settings and downloadable frames.</p>
<div class="grid ray-cards">{pipe_card}
<a class="card" href="ray-tracing/#logo"><img src="ray-tracing/media/{poster}" width="160" height="64" alt="Silver X and copper lettered arrow vane"><h3>X and rotating _eTaL</h3><p>{label}</p></a>
<a class="card" href="ray-tracing/#glass">{glass_image}<h3>Glass spheres and crystals</h3><p>{glass_label}</p></a>
{benchmark_card()}
</div></section>{pipe_dialog}'''


def build():
    assets = ROOT / "site-assets/ray/logo"
    manifest = json.loads((assets / "manifest.json").read_text())
    out = ROOT / "pages/ray-tracing"
    out.mkdir(parents=True, exist_ok=True)
    shutil.copytree(assets, out / "media/logo", dirs_exist_ok=True)
    (out / "glass.svg").write_text(GLASS + "\n")
    (out / "benchmark.svg").write_text(BOX + "\n")
    text = (ROOT / "templates/ray-tracing.html").read_text()
    still_dir = ROOT / "site-assets/ray/logo-still"
    still = ""
    if (still_dir / "manifest.json").is_file():
        m = json.loads((still_dir / "manifest.json").read_text())
        shutil.copytree(still_dir, out / "media/logo-still", dirs_exist_ok=True)
        still = f'''<figure id="native-still"><img class="native-still" src="media/logo-still/still.png" width="{m['width']}" height="{m['height']}" alt="Native-resolution ray-traced X_eTaL logo and arrow">
<figcaption><strong>{m['width']} &times; {m['height']} native CPU still</strong> &middot; {m['samples_per_pixel']} sample(s) per pixel. This is newly traced at this native resolution. Matched CPU/GPU timings are in the <a href="@@REPO@@/blob/main/docs/rtx5060-ray-bench.md">benchmark report</a>.</figcaption></figure>
<div class="links"><a href="media/logo-still/still.png">Open full-resolution PNG</a><a href="media/logo-still/still.tif" download>Uncompressed TIFF</a><a href="media/logo-still/masters.zip" download>Master + exact strip sources</a><a href="media/logo-still/manifest.json">Still settings</a></div>
<p class="muted">CPU library snapshot <code>{m['libraries'][:7]}</code>; language <code>{m['xetal'][:7]}</code>. Reproduce with <code>just ray-hires-cpu --libraries-ref {m['libraries']}</code>. The video below is the earlier low-resolution recording.</p>'''
    gpu_dir = ROOT / "site-assets/ray/logo-gpu"
    gpu = ""
    if (gpu_dir / "manifest.json").is_file():
        m = json.loads((gpu_dir / "manifest.json").read_text())
        shutil.copytree(gpu_dir, out / "media/logo-gpu", dirs_exist_ok=True)
        timing = next(line for line in m["timings"] if line.startswith("repeat 2 time:"))
        device_ms = float(re.search(r"kernels ([0-9.]+) ms", timing)[1])
        total_ms = float(re.search(r"total ([0-9.]+) ms", timing)[1])
        gpu = f'''<figure id="gpu-still"><img class="native-still" src="media/logo-gpu/still.png" width="{m['width']}" height="{m['height']}" alt="Native-resolution RTX ray-traced X_eTaL logo">
<figcaption><strong>{m['width']} &times; {m['height']} RTX GPU still</strong> &middot; one sample per pixel. Second resident run: {device_ms / 1000:.2f} s device work, {total_ms / 1000:.2f} s total including output readback. Initial GPU setup: 5.00 s.</figcaption></figure>
<div class="links"><a href="media/logo-gpu/still.png">Open GPU PNG</a><a href="media/logo-gpu/still.tif" download>GPU uncompressed TIFF</a><a href="media/logo-gpu/masters.zip" download>GPU masters + sources</a><a href="media/logo-gpu/manifest.json">Settings and timings</a></div>
<p class="muted">Shared X_eTaL math on RTX 5060 Ti; {m['execution_metrics']['launches']} launches for the complete scene. This recording's scalar-channel adapter traced each pixel three times; the current mapped-cell adapter traces once (step 053, docs/ray-performance.md). The same program passed CPU validation at 8 &times; 4; the CPU still below uses a different library snapshot and is not a matched timing baseline. These figure timings are individual observations; the matched, repeated CPU/GPU comparison is the <a href="@@REPO@@/blob/main/docs/rtx5060-ray-bench.md">benchmark report</a>. Reproduce with <code>just ray-render-regions --width 1280 --height 512</code>.</p>'''
    pair_dir = ROOT / "site-assets/ray/image-pair"
    pair = ""
    if (pair_dir / "manifest.json").is_file():
        m = json.loads((pair_dir / "manifest.json").read_text())
        shutil.copytree(pair_dir, out / "media/image-pair", dirs_exist_ok=True)
        comparison = m["cpu_comparison"]
        pixels = "RGB8 pixels are identical." if comparison["rgb8_different_channels"] == 0 else f"{comparison['rgb8_different_channels']} RGB8 channels differ; maximum byte difference {comparison['rgb8_max_absolute_difference']}."
        pair = f'''<details id="image-pair"><summary>CPU/GPU image validation downloads ({m['width']} &times; {m['height']})</summary>
<p>The exact same X_eTaL program produced both TIFFs. These small images test correctness, rather than presentation quality or performance. Maximum raw linear RGB error: {comparison['linear_max_absolute_error']:.3g}; maximum display RGB error: {comparison['display_max_absolute_error']:.3g}. {pixels}</p>
<div class="links"><a href="media/image-pair/cpu.png">CPU PNG</a><a href="media/image-pair/gpu.png">GPU PNG</a><a href="media/image-pair/cpu.tif" download>CPU TIFF</a><a href="media/image-pair/gpu.tif" download>GPU TIFF</a><a href="media/image-pair/masters.zip" download>Paired masters, raw Float arrays and source</a><a href="media/image-pair/manifest.json">Validation settings</a></div>
<p>Linear radiance is preserved before the shared X_eTaL display conversion. The host only quantizes RGB8 and encodes the images. Reproduce with <code>just ray-image-pair</code>.</p></details>'''
    glass_dir = ROOT / "site-assets/ray/glass-rtx"
    if (glass_dir / "manifest.json").is_file():
        gm = json.loads((glass_dir / "manifest.json").read_text())
        shutil.copytree(glass_dir, out / "media/glass-rtx", dirs_exist_ok=True)
        glass_sources = ray_sources.panel("glass-rtx", "media/glass-rtx", "examples/ray/glass-transport.xtl", [("scene.xtl", "Recorded glass scene and renderer (X_eTaL)")], "scripts/ray-render-regions.py", ["Scene", "Glass", "RayTrace", "Vector3"])
        glass = f'''<section id="glass"><h2>Glass spheres and crystals</h2><a href="media/glass-rtx/still.png"><img class="native-still" src="media/glass-rtx/still.png" width="{gm['width']}" height="{gm['height']}" alt="Native GPU glass transport preview with visible sampling artifacts"></a><p>Native {gm['width']} &times; {gm['height']} RTX transport preview. One sample per pixel, four interactions. Structured sampling bands and unresolved black paths remain; this is not the polished glass milestone.</p><div class="links"><a href="media/glass-rtx/still.png">Full-size PNG</a><a href="media/glass-rtx/still.tif" download>Uncompressed TIFF</a><a href="media/glass-rtx/masters.zip" download>Masters, source and raw Float results</a><a href="media/glass-rtx/manifest.json">Settings and validation</a></div>{glass_sources}</section>'''
        text = re.sub(r'<section id="glass".*?</section>', glass, text, count=1, flags=re.S)
    bench = benchmark_section(out)
    if bench:
        text = re.sub(r'<section id="benchmark".*?</section>', bench, text, count=1, flags=re.S)
    pipes = ray_pipe_site.section(out)
    text = text.replace('<section id="glass"', pipes + '<section id="glass"')
    if gpu:
        gpu += ray_sources.panel("logo-gpu", "media/logo-gpu", "examples/ray/logo.xtl", [("scene.xtl", "Recorded full GPU program (X_eTaL)")], "scripts/ray-render-regions.py", ["Scene", "Extrusion", "RayTrace", "Vector3"])
    if still:
        still += ray_sources.panel("logo-still", "media/logo-still", "examples/ray/logo.xtl", [("scene.xtl", "Equivalent full-frame CPU program (X_eTaL)")], "scripts/ray-render-cpu-tiles.py", ["Scene", "Extrusion", "RayTrace", "Vector3"], "This full-frame equivalent describes the CPU image. The master archive contains the exact executed strip programs.")
    if pair:
        pair_sources = ray_sources.panel("image-pair", "media/image-pair", "examples/ray/logo.xtl", [("scene.xtl", "Exact CPU/GPU validation program (X_eTaL)")], "scripts/ray-render-regions.py", ["RayTrace", "Scene", "Extrusion"])
    if pair:
        pair = pair.replace("</details>", pair_sources + "</details>")
    animation_sources = ray_sources.panel("logo", "media/logo", "examples/ray/logo.xtl", [("scene.xtl", "Recorded animation scene template (X_eTaL)")], "scripts/ray-animate-cpu.py", ["Scene", "Extrusion", "RayTrace", "Vector3"], "Exact per-frame programs and angles are preserved in the animation master archive.")
    text = text.replace('<details id="scene-source">', animation_sources + '<details id="scene-source">')
    values = {
        "GPU": gpu, "PAIR": pair, "HIRES": still, "WIDTH": str(manifest["width"]), "HEIGHT": str(manifest["height"]),
        "FRAMES": str(manifest["frame_count"]), "FPS": str(manifest["fps"]),
        "LAST": str(manifest["frame_count"] - 1), "REPO": REPO,
        "XETAL": html.escape(manifest["xetal"][:7]), "LIBRARIES": html.escape(manifest["libraries"][:7]),
        "SOURCE": html.escape((assets / "scene.xtl").read_text()),
        "DATA": json.dumps(dict(frames=manifest["frames"], fps=manifest["fps"])),
    }
    for name, value in values.items():
        text = text.replace("@@" + name + "@@", value)
    (out / "index.html").write_text(text)
    benchmark = "Cornell benchmark" if bench else "benchmark planned"
    print(f"pages: ray-tracing/index.html (native GPU/CPU logo, glass preview, pipe flight; {benchmark})")
