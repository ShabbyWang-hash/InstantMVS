# InstantMVS

**Training-free multi-view stereo on CUDA.** Turn calibrated JPEGs into a colored point cloud with a single command. No model weights or training step.

On a single **RTX 5090**, InstantMVS reconstructed ETH3D Meadow in **0.9773 s** and Pipes in **0.9748 s**, reaching **79.18%** and **91.15% F1 at 2 cm** with the official ETH3D evaluator. Both runs start from full-resolution images and include writing the colored point cloud.

[Quick start](#quick-start) · [Four operating points](#four-operating-points) · [DPE-MVS comparison](#dpe-mvs-comparison) · [Trial records](benchmarks/trials.json)

![Measured F1 and wall time on Meadow and Pipes](docs/quality.svg)

## Point clouds side by side

### Under one second

The right column shows the **same Fan45 preset** on both scenes. The chart above uses Triangle61 for Meadow because it achieved the higher 2 cm F1. Each row uses the same camera and projection for the two point clouds.

| Original DPE-MVS | InstantMVS · Fan45 |
|:---:|:---:|
| ![Meadow, DPE-MVS, camera 5](docs/meadow-upstream-5.jpg) | ![Meadow, Fan45, camera 5](docs/meadow-fan45-5.jpg) |
| Meadow · 83.35% F1 | **0.9651 s** · 76.31% F1 |
| ![Pipes, DPE-MVS, camera 1](docs/pipes-upstream-1.jpg) | ![Pipes, Fan45, camera 1](docs/pipes-fan45-1.jpg) |
| Pipes · 90.29% F1 | **0.9748 s** · 91.15% F1 |

F1 at 2 cm. Baseline values are medians. The views show how much of the building, grass, pipework and walls survives fusion.

### Original pipeline

**ETH3D Terrace** · 23 images at 6206 × 4136 · **7.24× faster** · F1 at 2 cm changed from **91.18% to 91.16%**. Each row shows both reconstructions through the same camera. Click an image for the full rendering.

| DPE-MVS · 1964.39 s | InstantMVS · Compact43 · 271.40 s |
|:---:|:---:|
| ![DPE-MVS Terrace camera 8](docs/terrace-upstream-8.jpg) | ![Compact43 Terrace camera 8](docs/terrace-compact43-8.jpg) |
| ![DPE-MVS Terrace camera 4](docs/terrace-upstream-4.jpg) | ![Compact43 Terrace camera 4](docs/terrace-compact43-4.jpg) |
| ![DPE-MVS Terrace camera 18](docs/terrace-upstream-18.jpg) | ![Compact43 Terrace camera 18](docs/terrace-compact43-18.jpg) |

## Quick start

Linux x86-64, Python 3, CUDA Toolkit with `nvcc`, a compatible C++17 compiler with OpenMP, OpenCV 4 development libraries and `pkg-config`. We built the release with CUDA 12.8 for RTX 5090 (SM 120).

```bash
git clone https://github.com/ShabbyWang-hash/InstantMVS.git
cd InstantMVS
python3 build.py fan45 -j 4
python3 -m pip install numpy Pillow
python3 demo.py example
./instantmvs example --check
./instantmvs example --preset fan45 -o output-fast
```

Open `output-fast/DPE/DPE.ply` in CloudCompare or MeshLab. NumPy and Pillow are only needed to generate the nine-camera demo. Pass `--opencv /path/to/prefix` to the build for a local OpenCV installation.

For your own data, use [DPE-MVS](https://github.com/M3phist0/DPE-MVS/tree/129e6530cd80ad4ab7697b1b7a8c9a305986c1a7/DPE-MVS) input prepared with `colmap2mvsnet.py`. Supply a new output directory for each run.

```text
scene/
  pair.txt
  images/00000000.jpg
  cams/00000000_cam.txt
  ...
```

Use equally sized baseline JPEGs with interleaved 4:2:0 sampling. Each camera file contains the world-to-camera matrix, intrinsics and depth range. Each reference needs 1–31 positive source pairs. The launcher links the inputs into the output directory. `--check` validates the view graph and file names on CPU.

## Four operating points

Full-resolution ETH3D inputs on a single NVIDIA GeForce RTX 5090. Meadow has 15 images at 6201 × 4135 and Pipes has 14 at 6220 × 4141. F1 is in percent. Each line pairs the time and scores of one run.

| Goal | Scene | Preset | Wall (s) ↓ | F1 @ 1 cm ↑ | F1 @ 2 cm ↑ | Scoring |
|---|---|---|---:|---:|---:|---|
| Original pipeline | Meadow | `compact43` | 201.6775 | 65.64 | 83.25 | ETH3D |
| | Pipes | `compact43` | 170.0871 | 85.57 | 90.30 | ETH3D |
| Minimum time | Meadow | `focus1` | **0.2502** | 15.25 | 27.29 | GPU screen |
| | Pipes | `focus2` | **0.2486** | 17.14 | 27.21 | GPU screen |
| Quality around 1.1 s | Meadow | `range98` | 1.1222 | 66.59 | 81.96 | ETH3D |
| | Pipes | `range98` | 1.0361 | 82.96 | 90.35 | ETH3D |
| Best below 1 s at 2 cm | Meadow | `triangle61` | **0.9773** | 58.62 | **79.18** | ETH3D |
| | Pipes | `fan45` | **0.9748** | 81.11 | **91.15** | ETH3D |
| Best below 1 s at 1 cm | Meadow | `broad28` | 0.7607 | **60.39** | 76.73 | ETH3D |
| | Pipes | `broad28` | 0.6821 | **82.15** | 89.55 | ETH3D |

For the shortest runs scored with the ETH3D evaluator, `aperture3` took **0.3066 s** on Meadow (30.20 / 45.42% F1) and **0.3152 s** on Pipes (29.53 / 40.49%). The minimum-time solvers sacrifice substantial surface coverage.

### Additional sub-second candidates

The development search used a separate, approximate GPU scoring pass. These candidates still need scoring with the ETH3D evaluator. We include them so the fastest high-scoring runs can be reproduced.

| Goal | Scene | Preset | Wall (s) ↓ | F1 @ 1 cm ↑ | F1 @ 2 cm ↑ | Scoring |
|---|---|---|---:|---:|---:|---|
| Best below 1 s at 2 cm | Meadow | `early` | **0.9582** | 64.87 | **82.30** | GPU screen |
| | Pipes | `mid` | **0.9994** | 82.06 | **92.29** | GPU screen |
| Best below 1 s at 1 cm | Meadow | `fast` | 0.9675 | **65.96** | 81.65 | GPU screen |
| | Pipes | `support` | 0.7531 | **85.88** | 92.05 | GPU screen |

Choose a [preset](configs) explicitly. The solver has no scene-name dispatch. For example, to run the quality preset on a new scene, use the following commands.

```bash
python3 build.py range98 -j 4
./instantmvs /path/to/scene --preset range98 -o output-quality
```

## DPE-MVS comparison

`compact43` keeps the DPE-MVS multiscale reference visits, strong and weak propagation, geometric feedback, disparity classification and ordered fusion. GPU JPEG decoding, resident state, packed working sets and a GPU fusion path reduce overhead. Parallel execution and floating-point differences can change individual points.

| ETH3D scene | DPE-MVS (s) | Compact43 (s) | Speedup | F1 @ 1 cm, original → ours | F1 @ 2 cm, original → ours |
|---|---:|---:|---:|---:|---:|
| Meadow | 1520.79 | 201.68 | **7.54×** | 65.64 → 65.64 | 83.35 → 83.25 |
| Pipes | 1030.39 | 170.09 | **6.06×** | 85.75 → 85.57 | 90.29 → 90.30 |
| Office | 2526.89 | 375.37 | **6.73×** | 88.57 → 88.13 | 93.93 → 93.73 |
| Terrace | 1964.39 | 271.40 | **7.24×** | 83.02 → 83.01 | 91.18 → 91.16 |

On **DTU Scan 24** (49 images, 1554 × 1162), the mean bidirectional point distance was **0.33620 mm** for Compact43 and **0.33737 mm** for DPE-MVS. Runtime fell from 369.03 s to 42.00 s (**8.79×**). Lower distance is better. This is a single-scan result.

## Published results on overlapping scenes

These are **different input resolutions**. FlashMVS reports 780 × 520, while InstantMVS uses 6201 × 4135 or 6220 × 4141 inputs and multiscale processing. The table gives context for point-cloud quality only. The two projects used different preparation and timing procedures.

| ETH3D F1 @ 2 cm | Input | Meadow | Pipes |
|---|---|---:|---:|
| FlashMVS precision, fixed fusion thresholds | 780 × 520 | 55.18% | 51.90% |
| FlashMVS precision, default adaptive thresholds | 780 × 520 | 46.15% | 37.42% |
| FlashMVS precision, 5 mm cap | 780 × 520 | 32.41% | 35.55% |
| InstantMVS, best locally evaluated under 1 s at 2 cm | Native | 79.18% | 91.15% |
| InstantMVS, Range98 | Native | 81.96% | 90.35% |

FlashMVS values come from its [per-scene fusion experiments](https://github.com/mixcafer/FlashMVS/blob/1883a6ac019c8d736dee3cbe289f01d10b48b110/flashmvs/benchmarks/stock/precision/fusion.json). Our [trial records](benchmarks/trials.json) include accuracy and completeness. [WishMVS](https://github.com/weiyixue999/WishMVS/tree/77ecd109cc488742a0f475182fc26c520a0d4a34) reports timings on Mip-NeRF 360 with a 512 px long edge and an RTX 4090. We found no corresponding ETH3D F1 values in that report.

## Measurement protocol

- **Clock.** A fresh solver process starts with a warm OS input cache. Timing covers initialization, reading, matching, fusion, writing the colored PLY and process exit. Scene preparation, scoring and an explicit disk sync are outside the timer. The upstream baseline keeps its default diagnostic writes.
- **ETH3D.** We ran the [official evaluator](https://github.com/ETH3D/multi-view-evaluation/tree/0daa4f4de036d47d37a6ba054c51fd66642ef896) locally. The baseline uses medians from 4 Meadow, 4 Pipes, 2 Office, 1 Terrace and 3 DTU trials. Each InstantMVS row is one measured trial.
- **GPU screen.** Our [approximate GPU evaluator](benchmarks/screen) uses float arithmetic and spatial bins. We selected runs separately by scene and tolerance from 635 Meadow and 712 Pipes trials under one second with stable sampled GPU allocations. These are development measurements. Runtime varies between launches, especially close to the one-second boundary.
- **Scope.** The sub-second measurements cover two scenes. The four-scene and DTU comparisons use Compact43. Scores from different evaluators should be compared separately.

[Reproduce the measurements](benchmarks/README.md) · [Raw measurements and hashes](benchmarks/trials.json) · [Source and dataset credits](NOTICE.md)

