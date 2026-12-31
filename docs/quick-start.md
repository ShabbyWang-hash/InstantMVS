# Quick start

Linux x86-64, Python 3, CUDA Toolkit with `nvcc`, a compatible C++17 compiler with OpenMP, OpenCV 4 development libraries and `pkg-config`. We built the release with CUDA 12.8 for RTX 5090 (SM 120).

## Run the demo

```bash
git clone https://github.com/ShabbyWang-hash/InstantMVS.git
cd InstantMVS
python3 build.py range98 -j 4
python3 -m pip install numpy Pillow
python3 demo.py example
./instantmvs example --check
./instantmvs example --preset range98 -o output-quality
```

Open `output-quality/DPE/DPE.ply` in CloudCompare or MeshLab. NumPy and Pillow are only needed to generate the nine-camera demo. Pass `--opencv /path/to/prefix` to the build for a local OpenCV installation.

## Reconstruct your scene

For your own data, use [DPE-MVS](https://github.com/M3phist0/DPE-MVS/tree/129e6530cd80ad4ab7697b1b7a8c9a305986c1a7/DPE-MVS) input prepared with `colmap2mvsnet.py`. Supply a new output directory for each run.

```text
scene/
  pair.txt
  images/00000000.jpg
  cams/00000000_cam.txt
  ...
```

Use equally sized baseline JPEGs with interleaved 4:2:0 sampling. Each camera file contains the world-to-camera matrix, intrinsics and depth range. Each reference needs 1–31 positive source pairs. The launcher links the inputs into the output directory. `--check` validates the view graph and file names on CPU.

```bash
./instantmvs /path/to/scene --check
./instantmvs /path/to/scene --preset range98 -o my-reconstruction
```

## Choose a configuration

The CLI uses the preset you choose. It never looks up the scene name to select an algorithm. Build each preset with `python3 build.py PRESET -j 4`, then use the same name with `--preset`.

| Goal | Preset | Notes |
|---|---|---|
| Sub-second reconstruction | `mid` or `early` | The headline GPU search results use `mid` for Pipes and `early` for Meadow. |
| Quality around one second | `range98` | The same configuration was evaluated on both scenes with the official ETH3D evaluator. |
| Original DPE-MVS pipeline | `compact43` | Retains the multiscale matching and fusion stages. |

See [all benchmark configurations](../benchmarks/results.md) and the [evaluation instructions](../benchmarks/README.md).
