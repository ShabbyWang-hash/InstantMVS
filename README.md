# InstantMVS

**Training-free multi-view stereo on CUDA.** Reconstruct a colored 3D point cloud from calibrated images on a single RTX 5090.

[Quick start](docs/quick-start.md) · [Benchmark details](benchmarks/results.md) · [Trial records](benchmarks/trials.json)

| ETH3D · Pipes | Mip-NeRF 360 · Kitchen |
|:---:|:---:|
| ![Camera moving around the pipes as a color sweep reveals depth](docs/pipes.webp) | ![Full orbit around the toy bulldozer on the kitchen table](docs/kitchen.webp) |
| **0.9994 s** · Color and depth | **279 views** · [Object crop](benchmarks/mipnerf360.md) |

[![Garden from 185 views, showing the fused point cloud, inverse depth and camera normals](docs/garden.jpg)](benchmarks/mipnerf360.md#garden-preview)

## 1. Sub-second reconstruction

The best run under one second on each ETH3D scene, scored with our [approximate GPU evaluator](benchmarks/results.md#sub-second-search).

| Scene | Input images | End-to-end time | F1 @ 2 cm |
|:---|:---|---:|---:|
| Pipes | 14 × 6K | **0.9994 s** | **92.29%** |
| Meadow | 15 × 6K | **0.9582 s** | **82.30%** |

Time includes loading the images, matching, fusion and writing the colored point cloud.

<details>
<summary>Compare DPE-MVS and InstantMVS from the same viewpoints</summary>

| DPE-MVS | InstantMVS |
|:---:|:---:|
| ![DPE-MVS point cloud of Pipes](docs/pipes-dpe.jpg) | ![InstantMVS point cloud of Pipes](docs/pipes-instant.jpg) |
| Pipes · 1,030.39 s | **Pipes · 0.9994 s** |
| ![DPE-MVS point cloud of Meadow](docs/meadow-dpe.jpg) | ![InstantMVS point cloud of Meadow](docs/meadow-instant.jpg) |
| Meadow · 1,520.79 s | **Meadow · 0.9582 s** |

Each pair shows the two point clouds with [identical cameras and rendering settings](benchmarks/results.md#point-cloud-rendering).

</details>

## 2. High-quality reconstruction in ~1.1 seconds

We used the same configuration for both scenes and scored the point clouds with the [official ETH3D evaluator](https://github.com/ETH3D/multi-view-evaluation).

| Scene | DPE-MVS | InstantMVS | Speedup | F1 @ 2 cm · DPE-MVS → InstantMVS |
|:---|---:|---:|---:|---:|
| Pipes | 1,030.39 s | **1.036 s** | **994×** | 90.29% → 90.35% |
| Meadow | 1,520.79 s | **1.122 s** | **1,355×** | 83.35% → 81.96% |

## 3. Accelerating the original DPE-MVS pipeline in System Level.

InstantMVS runs the [original DPE-MVS pipeline](https://github.com/M3phist0/DPE-MVS) **6.06–7.54× faster**. Across four ETH3D scenes, the mean absolute difference in F1 at 2 cm was **0.08 percentage points**.

[See all four scenes](benchmarks/results.md#original-pipeline) · [Reproduce the measurements](benchmarks/README.md) · [Credits](NOTICE.md)
