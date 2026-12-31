# InstantMVS

> _InstantMVS can reconstruct dense 3D point clouds from **calibrated 6K images** **in under a second**, with competitive geometric accuracy._<br>
> _You can also export **depth maps** and **normal maps** for each input view._

Training-free multi-view stereo on CUDA · [Quick start](docs/quick-start.md) · [Benchmarks](benchmarks/results.md) · [Citation](#citation) · [Contact](#contact)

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

[Same settings on both scenes (~1.1 s)](benchmarks/results.md#6k-reconstruction) · [Reproduce the ETH3D results](benchmarks/README.md)

## Mip-NeRF 360

On one RTX 5090, InstantMVS averaged **0.448 s** per scene for the reconstruction pipeline and **0.502 s** from launch to exit, including point cloud export. All six scenes used [one preset](configs/range98.json) and images resized to 780 px on the long edge.

| Scene | Views | Pipeline | Launch to exit | Sparse coverage |
|:---|---:|---:|---:|---:|
| Garden | 185 | 0.357 s | 0.409 s | 94.29% |
| Bicycle | 194 | 0.360 s | 0.413 s | 89.85% |
| Counter | 240 | 0.427 s | 0.485 s | 97.81% |
| Kitchen | 279 | 0.486 s | 0.541 s | 98.83% |
| Bonsai | 292 | 0.530 s | 0.582 s | 97.96% |
| Room | 311 | 0.527 s | 0.581 s | 96.32% |

Times are medians of three runs per scene. For [sparse coverage](benchmarks/mipnerf360.md#sparse-coverage-at-1-of-depth), a held-out COLMAP point counts as covered if its nearest reconstructed point lies within 1% of its median camera depth.

[Timing details](benchmarks/mipnerf360.md#what-the-timers-include) · [All 18 runs](benchmarks/mipnerf360.csv) · [Credits](NOTICE.md)

## Citation

<details>
<summary>BibTeX</summary>

If you use InstantMVS in your research, please cite the software with this BibTeX entry.

```bibtex
@misc{wang2026instantmvs,
  author  = {Wang, Tengkai and {Astra 6.3}},
  title   = {{InstantMVS}: Training-Free Multi-View Stereo on {CUDA}},
  year    = {2026},
  version = {Git revision 60a406d},
  url     = {https://github.com/ShabbyWang-hash/InstantMVS}
}
```

</details>

## Contact

For questions or collaboration, contact Tengkai Wang at [tengkai.wang@research.uwa.edu.au](mailto:tengkai.wang@research.uwa.edu.au).
