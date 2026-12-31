# Benchmark results

[Quick start](../docs/quick-start.md) · [Run the evaluators](README.md) · [Trial data](trials.json) · [Configuration files](../configs)

## 6K reconstruction

We ran both methods on the same calibrated images on one RTX 5090. The [official ETH3D evaluator](https://github.com/ETH3D/multi-view-evaluation/tree/0daa4f4de036d47d37a6ba054c51fd66642ef896) scored the original and accelerated point clouds against the same laser scans. All F1 scores in this table use a 2 cm tolerance.

| Scene | Method | Time | Speedup | F1 | Change from DPE-MVS |
|:---|:---|---:|---:|---:|---:|
| Pipes | DPE-MVS | 1,030.39 s | 1× | 90.29% | — |
| | InstantMVS · `mid` | **0.9994 s** | **1,031×** | **92.29%** | +1.99 pp |
| | Shared configuration · `range98` | 1.036 s | 994× | 90.35% | +0.06 pp |
| Meadow | DPE-MVS | 1,520.79 s | 1× | 83.35% | — |
| | InstantMVS · `early` | **0.9582 s** | **1,587×** | **82.30%** | −1.04 pp |
| | Shared configuration · `range98` | 1.122 s | 1,355× | 81.96% | −1.39 pp |

Speedups and percentage-point changes use unrounded values. The baseline is the median of four runs per scene. For InstantMVS we report individual runs. The shared configuration uses the same settings for both scenes. The sub-second runs use different settings selected on each scene.

## Sub-second search

We ranked candidates with the [approximate GPU evaluator](screen). We then scored the two selected 2 cm runs with the official ETH3D evaluator. Their regenerated PLY files matched the original SHA-256 hashes. The [trial records](trials.json) keep the original times, official scores and separate `gpu_screen` scores for the same two files. The following table shows the search scores only.

| Goal | Scene | Preset | Wall (s) ↓ | F1 @ 1 cm ↑ | F1 @ 2 cm ↑ | Scoring |
|---|---|---|---:|---:|---:|---|
| Best below 1 s at 2 cm | Meadow | `early` | **0.9582** | 64.87 | **82.30** | GPU screen |
| | Pipes | `mid` | **0.9994** | 82.06 | **92.29** | GPU screen |
| Best below 1 s at 1 cm | Meadow | `fast` | 0.9675 | **65.96** | 81.65 | GPU screen |
| | Pipes | `support` | 0.7531 | **85.88** | 92.05 | GPU screen |

## Individual runs

Full-resolution ETH3D inputs on a single NVIDIA GeForce RTX 5090. Meadow has 15 images at 6201 × 4135 and Pipes has 14 at 6220 × 4141. F1 is in percent. Each line pairs the time and scores of one run.

| Goal | Scene | Preset | Wall (s) ↓ | F1 @ 1 cm ↑ | F1 @ 2 cm ↑ | Scoring |
|---|---|---|---:|---:|---:|---|
| Original pipeline | Meadow | `compact43` | 201.6775 | 65.64 | 83.25 | ETH3D |
| | Pipes | `compact43` | 170.0871 | 85.57 | 90.30 | ETH3D |
| Minimum time | Meadow | `focus1` | **0.2502** | 15.25 | 27.29 | GPU screen |
| | Pipes | `focus2` | **0.2486** | 17.14 | 27.21 | GPU screen |
| Quality around 1.1 s | Meadow | `range98` | 1.1222 | 66.59 | 81.96 | ETH3D |
| | Pipes | `range98` | 1.0361 | 82.96 | 90.35 | ETH3D |
| Best below 1 s at 2 cm | Meadow | `early` | **0.9582** | 64.87 | **82.30** | ETH3D |
| | Pipes | `mid` | **0.9994** | 82.06 | **92.29** | ETH3D |
| Other sub-second runs | Meadow | `triangle61` | **0.9773** | 58.62 | **79.18** | ETH3D |
| | Pipes | `fan45` | **0.9748** | 81.11 | **91.15** | ETH3D |
| Other sub-second runs | Meadow | `broad28` | 0.7607 | **60.39** | 76.73 | ETH3D |
| | Pipes | `broad28` | 0.6821 | **82.15** | 89.55 | ETH3D |

For the shortest runs scored with the ETH3D evaluator, `aperture3` took **0.3066 s** on Meadow (30.20 / 45.42% F1) and **0.3152 s** on Pipes (29.53 / 40.49%). The minimum-time solvers sacrifice substantial surface coverage.

![Wall time and F1 for both scenes](../docs/quality.svg)

## Original pipeline

`compact43` keeps the DPE-MVS multiscale reference visits, strong and weak propagation, geometric feedback, disparity classification and ordered fusion. GPU JPEG decoding, resident state, packed working sets and a GPU fusion path reduce overhead. Parallel execution and floating-point differences can change individual points.

| ETH3D scene | DPE-MVS (s) | Compact43 (s) | Speedup | F1 @ 1 cm, original → ours | F1 @ 2 cm, original → ours |
|---|---:|---:|---:|---:|---:|
| Meadow | 1520.79 | 201.68 | **7.54×** | 65.64 → 65.64 | 83.35 → 83.25 |
| Pipes | 1030.39 | 170.09 | **6.06×** | 85.75 → 85.57 | 90.29 → 90.30 |
| Office | 2526.89 | 375.37 | **6.73×** | 88.57 → 88.13 | 93.93 → 93.73 |
| Terrace | 1964.39 | 271.40 | **7.24×** | 83.02 → 83.01 | 91.18 → 91.16 |

On **DTU Scan 24** (49 images, 1554 × 1162), the mean bidirectional point distance was **0.33620 mm** for Compact43 and **0.33737 mm** for DPE-MVS. Runtime fell from 369.03 s to 42.00 s (**8.79×**). Lower distance is better. This is a single-scan result.

The mean absolute difference in F1 at 2 cm uses the unrounded scene scores. The four absolute differences were 0.09245, 0.00810, 0.20485 and 0.02040 percentage points in table order. Their mean is 0.08145 percentage points. Speedups use unrounded baseline medians divided by individual trial times.

## Point cloud rendering

The side-by-side images on the [homepage](../README.md) use the same calibrated camera and rasterizer for each pair. We regenerated the two InstantMVS point clouds using the original inputs, binaries and arguments. The SHA-256 values of all four PLY files matched their [trial records](trials.json). The times in the comparison use the upstream medians and the original InstantMVS runs. Rendering is outside the timers.

| ETH3D scene | Camera | DPE-MVS trial | InstantMVS trial |
|---|---:|---|---|
| Pipes | 1 | `upstream-pipes-02` | `f64mid-pipes-01` |
| Meadow | 5 | `upstream-meadow-02` | `r148early-meadow-01` |

The [renderer](render.cpp) projects the stored XYZ coordinates and vertex colors to a 1152 × 768 image. It uses round points with a 1.5-pixel diameter, a nearest-depth buffer and 2× supersampling along each axis. Uncovered pixels retain the background color. To render a pair, run the appropriate command once on each solver's cloud and change the output name.

```bash
g++ -std=c++17 -O3 benchmarks/render.cpp $(pkg-config --cflags --libs opencv4) -o render
./render pipes.ply /path/to/pipes/cams/00000001_cam.txt 6220 4141 pipes.jpg
./render meadow.ply /path/to/meadow/cams/00000005_cam.txt 6201 4135 meadow.jpg
```

### Animated point clouds

The Pipes animation uses the same `f64mid-pipes-01` cloud as the still comparison. A moving camera and a color sweep reveal depth in the reference camera frame. The depth colors incorporate vertex brightness and local depth shading. The [Kitchen orbit](mipnerf360.md) uses a separate reconstruction with stricter fusion. Both animations render the measured vertices with a depth buffer and supersampling.

## Additional visual comparisons

### Under one second

The right column shows the **same Fan45 preset** on both scenes. Each row uses the same camera and projection for the two point clouds.

| Original DPE-MVS | InstantMVS · Fan45 |
|:---:|:---:|
| ![Meadow, DPE-MVS, camera 5](../docs/meadow-upstream-5.jpg) | ![Meadow, Fan45, camera 5](../docs/meadow-fan45-5.jpg) |
| Meadow · 83.35% F1 | **0.9651 s** · 76.31% F1 |
| ![Pipes, DPE-MVS, camera 1](../docs/pipes-upstream-1.jpg) | ![Pipes, Fan45, camera 1](../docs/pipes-fan45-1.jpg) |
| Pipes · 90.29% F1 | **0.9748 s** · 91.15% F1 |

F1 at 2 cm. Baseline values are medians. The views show how much of the building, grass, pipework and walls survives fusion.

### Terrace

**ETH3D Terrace** · 23 images at 6206 × 4136 · **7.24× faster** · F1 at 2 cm changed from **91.18% to 91.16%**. Each row shows both reconstructions through the same camera. Click an image for the full rendering.

| DPE-MVS · 1964.39 s | InstantMVS · Compact43 · 271.40 s |
|:---:|:---:|
| ![DPE-MVS Terrace camera 8](../docs/terrace-upstream-8.jpg) | ![Compact43 Terrace camera 8](../docs/terrace-compact43-8.jpg) |
| ![DPE-MVS Terrace camera 4](../docs/terrace-upstream-4.jpg) | ![Compact43 Terrace camera 4](../docs/terrace-compact43-4.jpg) |
| ![DPE-MVS Terrace camera 18](../docs/terrace-upstream-18.jpg) | ![Compact43 Terrace camera 18](../docs/terrace-compact43-18.jpg) |

## Native 6K comparison

*Local results as of 31 December 2026, 05:25:09 UTC · One RTX 5090 · ETH3D training scenes*

We measured **F1 at 2 cm** on the same undistorted photos and laser scans using the official ETH3D evaluator. We checked that camera intrinsics and poses matched across input formats. Each project used its own view selection and multiscale processing.

| Scene | Native input | InstantMVS · sub-second | FlashMVS · best of three | WishMVS · default |
|:---|---:|---:|---:|---:|
| Pipes | 14 images · 6220 × 4141 | 92.29% | 59.17% | 43.85% |
| Meadow | 15 images · 6201 × 4135 | 82.30% | 63.01% | 46.17% |

For each scene we selected the highest-scoring sub-second InstantMVS run and the highest score across three FlashMVS fusion settings. WishMVS used its default matching and fusion settings. The table below includes the shared InstantMVS preset and all three FlashMVS runs.

<details>
<summary>All configurations and two-scene means</summary>

| Method and settings | Pipes F1 @ 2 cm | Meadow F1 @ 2 cm | Mean |
|:---|---:|---:|---:|
| InstantMVS, sub-second | 92.29% | 82.30% | 87.30% |
| InstantMVS, shared settings | 90.35% | 81.96% | 86.16% |
| FlashMVS, precision | 57.81% | 63.01% | 60.41% |
| FlashMVS, precision with fixed thresholds | 59.17% | 61.33% | 60.25% |
| FlashMVS, precision with 5 mm cap | 57.79% | 62.38% | 60.09% |
| WishMVS, default matching and fusion | 43.85% | 46.17% | 45.01% |

</details>

The [per-run CSV](eth3d-6k.csv) gives accuracy and completeness at 2 cm, F1 at 1, 2 and 5 cm, vertex counts and SHA-256 hashes. Scores in the CSV are fractions. All runs used the same [official evaluator](https://github.com/ETH3D/multi-view-evaluation/tree/0daa4f4de036d47d37a6ba054c51fd66642ef896) and original scan alignment. We scored the full fused clouds without cropping or additional registration. Means use unrounded scene scores.

- **InstantMVS** uses the two [selected sub-second trials](#sub-second-search) from [trials.json](trials.json). The shared configuration uses `range98` on both scenes.
- **[FlashMVS](https://github.com/mixcafer/FlashMVS/tree/1883a6ac019c8d736dee3cbe289f01d10b48b110)** uses `--preset precision --max-size 0`. We tested the default adaptive thresholds, `--fixed-tolerance` and `--max-depth-diff 0.005` separately.
- **[WishMVS](https://github.com/weiyixue999/WishMVS/tree/77ecd109cc488742a0f475182fc26c520a0d4a34)** uses the original image width with default matching, recovery and fusion. We exported the PLY directly from the solver without writing individual depth or normal maps.

We ran all three methods locally on these two ETH3D training scenes. See [Mip-NeRF 360 timings](mipnerf360.md#timing) for the separate six-scene study.

<details>
<summary>Reproduce the FlashMVS and WishMVS runs</summary>

Use the linked revisions above. Convert each ETH3D `dslr_calibration_undistorted` text model to COLMAP binary with `pycolmap.Reconstruction(...).write_binary(...)` and use the original `images/` directory. We used PyCOLMAP 4.1.1 and CUDA 12.8. InstantMVS used its [DPE-MVS input conversion](README.md#running-a-preset), which re-encodes the photographs.

For FlashMVS, run `python -m flashmvs --model "$model" --images "$images" --out "$out" --preset precision --max-size 0`. Repeat with each additional flag above in a fresh output directory.

For WishMVS, set `--width 6220` for Pipes and `--width 6201` for Meadow. Our compiler hid the `wishmvs_run` entry point, so we added `__attribute__((visibility("default")))` to its C declaration for Python access. The reconstruction code was unchanged. After building, the following Python calls reproduce the point cloud export with the WishMVS `src` directory on `PYTHONPATH`.

```python
from pathlib import Path
from wishmvs import backend
from wishmvs.config import Settings
from wishmvs.formats import save_cloud
from wishmvs.scene import prepare

def export_cloud(images, model, out, width):
    cfg = Settings(images=Path(images), sparse=Path(model), out=Path(out), width=width)
    lib = backend.load()
    backend.initialize(lib, cfg.device)
    scene = prepare(cfg, native=lib)
    buffers = backend.allocate(cfg, *scene.photos.shape[:3])
    count = backend.solve(lib, cfg, scene, buffers, lambda first, count: None)
    cfg.out.mkdir(parents=True, exist_ok=False)
    save_cloud(cfg.out, buffers.points[:count])
```

Score each `fused.ply` with the [same ETH3D command](README.md#running-a-preset), using the corresponding scene's `dslr_scan_eval/scan_alignment.mlp`.

</details>

## Published results on overlapping scenes

These are **different input resolutions**. FlashMVS reports 780 × 520, while InstantMVS uses 6201 × 4135 or 6220 × 4141 inputs and multiscale processing. The table gives context for point-cloud quality only. The two projects used different preparation and timing procedures.

| ETH3D F1 @ 2 cm | Input | Meadow | Pipes |
|---|---|---:|---:|
| FlashMVS precision, fixed fusion thresholds | 780 × 520 | 55.18% | 51.90% |
| FlashMVS precision, default adaptive thresholds | 780 × 520 | 46.15% | 37.42% |
| FlashMVS precision, 5 mm cap | 780 × 520 | 32.41% | 35.55% |
| InstantMVS, best locally evaluated under 1 s at 2 cm | Native | 82.30% | 92.29% |
| InstantMVS, Range98 | Native | 81.96% | 90.35% |

FlashMVS values come from its [per-scene fusion experiments](https://github.com/mixcafer/FlashMVS/blob/1883a6ac019c8d736dee3cbe289f01d10b48b110/flashmvs/benchmarks/stock/precision/fusion.json). Our [trial records](trials.json) include accuracy and completeness. [WishMVS](https://github.com/weiyixue999/WishMVS/tree/77ecd109cc488742a0f475182fc26c520a0d4a34) reports timings on Mip-NeRF 360 with a 512 px long edge and an RTX 4090. We found no corresponding ETH3D F1 values in that report.

## Measurement protocol

- **Clock.** A fresh solver process starts with a warm OS input cache. Timing covers initialization, reading, matching, fusion, writing the colored PLY and process exit. Scene preparation, scoring and an explicit disk sync are outside the timer. The upstream baseline keeps its default diagnostic writes.
- **ETH3D.** We ran the [official evaluator](https://github.com/ETH3D/multi-view-evaluation/tree/0daa4f4de036d47d37a6ba054c51fd66642ef896) locally. The baseline uses medians from 4 Meadow, 4 Pipes, 2 Office, 1 Terrace and 3 DTU trials. Each InstantMVS row is one measured trial.
- **GPU screen.** Our [approximate GPU evaluator](screen) uses float arithmetic and spatial bins. We selected runs separately by scene and tolerance from 635 Meadow and 712 Pipes trials under one second with stable sampled GPU allocations. These are development measurements. Runtime varies between launches, especially close to the one-second boundary.
- **Scope.** The sub-second measurements cover two scenes. The four-scene and DTU comparisons use Compact43. Scores from different evaluators should be compared separately.

[Reproduce the measurements](README.md) · [Raw measurements and hashes](trials.json) · [Source and dataset credits](../NOTICE.md)
