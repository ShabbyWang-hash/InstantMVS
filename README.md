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

[Same settings on both scenes (~1.1 s)](benchmarks/results.md#6k-reconstruction) · [Reproduce the ETH3D results](benchmarks/README.md) · [Method comparisons](benchmarks/results.md#native-6k-comparison)

## Mip-NeRF 360

On a single RTX 5090, InstantMVS reconstructed six scenes with **185–311 views** each using one preset and a 780 px long edge. The average time per scene was **0.502 s** from launch to exit, including point cloud export.

[Per-scene timings and settings](benchmarks/mipnerf360.md#timing) · [All 18 runs](benchmarks/mipnerf360.csv) · [Credits](NOTICE.md)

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
