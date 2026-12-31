# Reproducing a result

Run the following commands from the repository root. The report uses only the Python standard library.

```bash
python3 benchmarks/report.py
```

This checks the source manifests, joins the original executable hashes to their trial records, verifies F1 against accuracy and completeness and compares the chart with the data. Add `--write` to regenerate the figure. ETH3D score triples in [trials.json](trials.json) store accuracy, completeness and F1 as fractions. The DTU fields are distances in millimeters.

## Running a preset

Prepare the same undistorted scene with the [DPE-MVS converter](https://github.com/M3phist0/DPE-MVS/tree/129e6530cd80ad4ab7697b1b7a8c9a305986c1a7/DPE-MVS) at scale factor 1. Preserve the positive pair lists and the depth ranges. Keep preparation outside the timer. Read the inputs once to warm the file cache. Replace the paths and the preset as needed.

```bash
SCENE=/path/to/converted/scene
GT=/path/to/dslr_scan_eval/scan_alignment.mlp
PRESET=triangle61
python3 build.py "$PRESET" -j 4
./instantmvs "$SCENE" --check
cat "$SCENE"/images/*.jpg "$SCENE"/cams/*_cam.txt "$SCENE"/pair.txt > /dev/null
./instantmvs "$SCENE" --preset "$PRESET" -o trial-01
```

Each [configuration](../configs) contains the arguments used in the measured process. A preset uses a standalone source tree or a subset of the shared sources with a version-specific overlay. The `mid` and `fan45` presets use the same solver build with different arguments. The launcher creates a new directory, links the inputs and times a fresh solver process through exit. The binary PLY has three 32-bit position fields followed by three color bytes in blue, green, red order.

Run the [ETH3D multi-view evaluator](https://github.com/ETH3D/multi-view-evaluation/tree/0daa4f4de036d47d37a6ba054c51fd66642ef896) with default beam and voxel settings and the original alignment. No extra registration is applied.

```bash
OMP_NUM_THREADS=4 ETH3DMultiViewEvaluation \
  --reconstruction_ply_path trial-01/DPE/DPE.ply \
  --ground_truth_mlp_path "$GT" --tolerances 0.01,0.02,0.05
```

For the separate approximate search scores, use the CUDA evaluator on the same prediction and alignment.

```bash
nvcc -O3 -arch=sm_120 -std=c++17 -lineinfo -Ibenchmarks/screen \
  benchmarks/screen/screen.cu -o build/screen
build/screen trial-01/DPE/DPE.ply "$GT"
```

## Reading the numbers

Each InstantMVS row is an observed run. We selected the two sub-second runs on the development scenes using the GPU evaluator at 2 cm. We also scored both selected point clouds with the official ETH3D evaluator. In those two entries, `scores` contains the official results and `gpu_screen.scores` preserves the search values. The archive contains the reported runs and baseline repeats, not the entire development search. A successful run under one second does not establish a latency guarantee.

The baseline uses the original DPE-MVS release options, including diagnostic writes, with a build targeting SM 120. The elapsed wall time includes process and CUDA initialization, decode, matching, fusion and file output. Disk persistence after process exit and evaluation are excluded. A stable sample of other GPU allocations does not ensure an idle GPU.

The source package was rebuilt using CUDA 12.8. The multiset of SHA-256 hashes of the compiled SM 120 kernel instruction sections matched the measured executables for all twelve presets. Whole-program hashes can change with the build path and toolchain. This comparison covers device instructions only. Timings and scores refer to the original experiments.

