# InstantMVS

> _InstantMVS turns **calibrated 6K images** into dense 3D point clouds **in under a second** while maintaining highly competitive geometric accuracy._<br>
> _You can also export **depth maps** and **normal maps** for each input view._

Training-free multi-view stereo on CUDA · [Quick start](docs/quick-start.md) · [Benchmarks](benchmarks/results.md)

| ETH3D · Pipes | Mip-NeRF 360 · Kitchen |
|:---:|:---:|
| ![Pipes point cloud with a sweep from color to depth](docs/pipes.webp) | ![Orbit around the toy bulldozer in Kitchen](docs/kitchen.webp) |
| **14 × 6K** · 41.5M points · **0.9994 s** | **279 views** · [Object crop](benchmarks/mipnerf360.md) |

[![Garden from 185 views with synchronized point cloud, depth and camera normals](docs/garden.webp)](benchmarks/mipnerf360.md#garden-preview)

## 6K reconstruction on one RTX 5090

| Scene | Input | DPE-MVS | InstantMVS | Speedup | F1 @ 2 cm · DPE-MVS → ours |
|:---|---:|---:|---:|---:|---:|
| Pipes | 14 × 6K | 1,030.39 s | **0.9994 s** | **1,031×** | 90.29% → **92.29%** |
| Meadow | 15 × 6K | 1,520.79 s | **0.9582 s** | **1,587×** | 83.35% → **82.30%** |

Both methods used the same calibrated images and the [official ETH3D evaluator](https://github.com/ETH3D/multi-view-evaluation). Times include loading images and writing the point cloud. We report the median of four DPE-MVS runs and the [best sub-second InstantMVS run per scene](benchmarks/results.md#sub-second-search).

<details>
<summary>Compare the point clouds from identical viewpoints</summary>

| DPE-MVS | InstantMVS |
|:---:|:---:|
| ![DPE-MVS on Pipes](docs/pipes-dpe.jpg) | ![InstantMVS on Pipes](docs/pipes-instant.jpg) |
| Pipes · 1,030.39 s | **Pipes · 0.9994 s** |
| ![DPE-MVS on Meadow](docs/meadow-dpe.jpg) | ![InstantMVS on Meadow](docs/meadow-instant.jpg) |
| Meadow · 1,520.79 s | **Meadow · 0.9582 s** |

[Camera and rendering settings](benchmarks/results.md#point-cloud-rendering)

</details>

System optimizations alone sped up the [original DPE-MVS pipeline](benchmarks/results.md#original-pipeline) **6.06–7.54×** across four ETH3D scenes, with a mean absolute change of **0.08 percentage points** in F1 at 2 cm.

[Same settings on both scenes (~1.1 s)](benchmarks/results.md#6k-reconstruction) · [Reproduce the results](benchmarks/README.md) · [Credits](NOTICE.md)
