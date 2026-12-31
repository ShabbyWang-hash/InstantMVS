# InstantMVS

> _InstantMVS turns **calibrated 6K images** into dense 3D point clouds **in under a second** while maintaining highly competitive geometric accuracy._<br>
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

## Speed and accuracy comparisons

*Results as of 31 December 2026, 05:25:09 UTC*

### ETH3D · 6K point cloud accuracy

**InstantMVS scored the highest F1 at 2 cm on both scenes** in our comparison with FlashMVS and WishMVS. We scored all three methods locally with the official ETH3D evaluator and the same laser scans.

| Scene | Native input | InstantMVS | FlashMVS | WishMVS |
|:---|---:|---:|---:|---:|
| Pipes | 14 images · 6220 × 4141 | **92.29%** | 59.17% | 43.85% |
| Meadow | 15 images · 6201 × 4135 | **82.30%** | 63.01% | 46.17% |

For each scene we report the best sub-second InstantMVS result, the best of three FlashMVS fusion settings and the WishMVS result with default matching and fusion. [All settings and scores](benchmarks/results.md#native-6k-comparison)

### Mip-NeRF 360

InstantMVS had the lowest reported time on each of the six scenes below. On the four scenes that both projects tested at 780 × 520 on an RTX 5090, InstantMVS averaged **0.493 s** per scene and FlashMVS averaged **0.799 s**.

| Scene | Views | InstantMVS<br>RTX 5090 · 780 px | [FlashMVS](https://github.com/mixcafer/FlashMVS/blob/1883a6ac019c8d736dee3cbe289f01d10b48b110/flashmvs/benchmarks/stock/precision/README.md#L40-L51)<br>RTX 5090 · 780 px | [WishMVS](https://github.com/weiyixue999/WishMVS/blob/77ecd109cc488742a0f475182fc26c520a0d4a34/README.md#L34-L51)<br>RTX 4090 · 512 px |
|:---|---:|---:|---:|---:|
| Garden | 185 | **0.357 s** | — | 0.617 s |
| Bicycle | 194 | **0.360 s** | — | 0.638 s |
| Counter | 240 | **0.427 s** | 0.712 s | 0.933 s |
| Kitchen | 279 | **0.486 s** | 0.887 s | 0.946 s |
| Bonsai | 292 | **0.530 s** | 0.825 s | 1.467 s |
| Room | 311 | **0.527 s** | 0.769 s | 1.117 s |

Across all six scenes, InstantMVS averaged **0.448 s** per scene, or **0.502 s** from launch to exit. All 18 runs finished in **under 0.60 s**.

The RTX 5090 columns show median pipeline times for point clouds. InstantMVS writes to a RAM disk. FlashMVS and WishMVS include disk synchronization. WishMVS reports warm runs.

[Fresh-process times and benchmark settings](benchmarks/mipnerf360.md#timing) · [Per-run data](benchmarks/mipnerf360.csv) · [Credits](NOTICE.md)

## Citation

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

## Contact

For questions or collaboration, contact Tengkai Wang at [tengkai.wang@research.uwa.edu.au](mailto:tengkai.wang@research.uwa.edu.au).
