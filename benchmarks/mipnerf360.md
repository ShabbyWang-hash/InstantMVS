# Mip-NeRF 360 point clouds

InstantMVS reconstructed six [Mip-NeRF 360](https://jonbarron.info/mipnerf360/) scenes with one [release configuration](../configs/range98.json). Each scene has 185–311 calibrated images with a 780 px long edge.

## Timing

On one RTX 5090, InstantMVS averaged **0.448 s** per scene for the pipeline and **0.502 s** from launch to exit. We measured InstantMVS locally and used the published results for FlashMVS and WishMVS.

### Point cloud reconstruction

InstantMVS and FlashMVS report pipeline times on an RTX 5090. WishMVS reports warm runs at a lower resolution on an RTX 4090. The [timing protocols](#what-the-timers-include) also differ in view selection and disk synchronization.

| Scene | Views | InstantMVS pipeline<br>RTX 5090 · 780 px | [FlashMVS pipeline](https://github.com/mixcafer/FlashMVS/blob/1883a6ac019c8d736dee3cbe289f01d10b48b110/flashmvs/benchmarks/stock/precision/README.md#L40-L51)<br>RTX 5090 · 780 px | [WishMVS warm](https://github.com/weiyixue999/WishMVS/blob/77ecd109cc488742a0f475182fc26c520a0d4a34/README.md#L34-L51)<br>RTX 4090 · 512 px |
|:---|---:|---:|---:|---:|
| Garden | 185 | 0.357 s | — | 0.617 s |
| Bicycle | 194 | 0.360 s | — | 0.638 s |
| Counter | 240 | 0.427 s | 0.712 s | 0.933 s |
| Kitchen | 279 | 0.486 s | 0.887 s | 0.946 s |
| Bonsai | 292 | 0.530 s | 0.825 s | 1.467 s |
| Room | 311 | 0.527 s | 0.769 s | 1.117 s |

Each row shows the median of three runs for InstantMVS and FlashMVS and five warm runs for WishMVS. A dash marks a scene missing from the corresponding report. On the four shared scenes at 780 × 520, the mean pipeline times were 0.493 s for InstantMVS and 0.799 s for FlashMVS.

### Process launch to exit

These times include startup and shutdown. Each mean gives equal weight to the unrounded scene medians.

| Scene | InstantMVS | FlashMVS |
|:---|---:|---:|
| Garden | 0.409 s | — |
| Bicycle | 0.413 s | — |
| Counter | 0.485 s | 0.947 s |
| Kitchen | 0.541 s | 1.112 s |
| Bonsai | 0.582 s | 1.055 s |
| Room | 0.581 s | 0.996 s |
| Mean, four shared scenes | 0.547 s | 1.027 s |
| Mean, all six scenes | 0.502 s | — |

### What the timers include

- **InstantMVS.** We warmed the file cache and excluded one Garden warm-up. We rotated the scene order over three rounds and started a new solver process for each run. No other compute jobs were active on the GPU. The pipeline timer starts before reading cameras and images and stops after writing the fused PLY to a RAM disk (`/dev/shm`) without `fsync`. The fresh-process timer also includes startup and shutdown. Camera estimation, image resizing, view pairing, evaluation and visualization happen outside both timers.
- **FlashMVS.** We used the published [`cloud_only` medians](https://github.com/mixcafer/FlashMVS/blob/1883a6ac019c8d736dee3cbe289f01d10b48b110/flashmvs/benchmarks/stock/precision/timings.json) for the `precision` preset. Its [timing protocol](https://github.com/mixcafer/FlashMVS/blob/1883a6ac019c8d736dee3cbe289f01d10b48b110/flashmvs/benchmarks/stock/precision/README.md#L40-L51) includes loading the sparse model, selecting views and synchronizing output to disk. The process times include Python and CUDA startup. The [FlashMVS homepage](https://github.com/mixcafer/FlashMVS/blob/1883a6ac019c8d736dee3cbe289f01d10b48b110/README.md#L81-L92) reports a separate run that also saves depth maps.
- **WishMVS.** We used the [published medians](https://github.com/weiyixue999/WishMVS/blob/77ecd109cc488742a0f475182fc26c520a0d4a34/benchmarks/data/mipnerf360.csv) from five warm runs per scene on an RTX 4090 at 512 px. [WishMVS](https://github.com/weiyixue999/WishMVS/blob/77ecd109cc488742a0f475182fc26c520a0d4a34/README.md#L34-L51) holds out 15% of sparse tracks and includes disk synchronization.

The [per-run CSV](mipnerf360.csv) contains all 18 timed runs. All three runs of each scene produced identical point cloud hashes. We used separate reconstruction settings for the [Kitchen animation](../docs/kitchen.webp) and [Garden preview](#garden-preview).

## Sparse coverage at 1% of depth

We held out 10% of entire COLMAP tracks with [FlashMVS preparation](https://github.com/mixcafer/FlashMVS/blob/1883a6ac019c8d736dee3cbe289f01d10b48b110/flashmvs/benchmarks/stock/prepare.py) and seed 2026. We discarded duplicate reference coordinates and those also present in retained tracks. Each score is the fraction of remaining reference points with a fused vertex within 1% of the median camera depth of that point, using [track_distance.py](https://github.com/mixcafer/FlashMVS/blob/1883a6ac019c8d736dee3cbe289f01d10b48b110/flashmvs/benchmarks/stock/track_distance.py). This one-way test measures coverage. It does not penalize extra points or measure dense accuracy. The ETH3D F1 scores use different data and metrics.

| Scene | Views | Image size | Reference points | Release | Gallery |
|---|---:|---:|---:|---:|---:|
| Kitchen | 279 | 780 × 520 | 22,418 | 98.83% | 97.76% |
| Bonsai | 292 | 780 × 520 | 19,890 | 97.96% | 94.50% |
| Counter | 240 | 780 × 520 | 15,040 | 97.81% | 93.21% |
| Room | 311 | 780 × 520 | 11,018 | 96.32% | 87.33% |
| Garden | 185 | 780 × 506 | 13,491 | 94.29% | 88.16% |
| Bicycle | 194 | 780 × 518 | 5,241 | 89.85% | 75.39% |

## Reconstruction

We resized the images, encoded the DPE-MVS inputs as quality-95 JPEGs and selected up to 20 source views per image using shared tracks and triangulation angles. The release column uses [Range98](../configs/range98.json). The gallery uses the same executable with more fine-scale matching and direct fusion. Each candidate needs support from at least five source views and four neighboring pixels. Both columns use the entire output point cloud before rendering.

To run the **timed release configuration** on a [prepared scene](../docs/quick-start.md), start in the repository root. The solver prints `internal_seconds` for the pipeline. The launcher prints the full solver process time.

```bash
python3 build.py range98 -j 4
scene=/path/to/prepared/scene
cat "$scene"/images/*.jpg "$scene"/cams/*_cam.txt "$scene"/pair.txt > /dev/null
out=$(mktemp -d /dev/shm/instantmvs.XXXXXXXX) || exit 1
./instantmvs "$scene" --preset range98 -o "$out/release"
```

For the **Kitchen gallery configuration**, use the same build and prepared inputs with a new output directory.

```bash
out=gallery-output
mkdir "$out" && ln -s "$(realpath "$scene")"/{images,cams,pair.txt} "$out/" || exit 1
./build/range98 "$out" \
  --orient 1 --motion-prior .7 --writer 2 --geometry .04 --levels 1,2,3,4,4 \
  --patch 5 --fine-search 2 --models 40 --hold --model-cost .07 --visibility .18 \
  --local 3 --calibrate 2 --envelope 1.5 --clearance .08 --anchor 2 --anchor-level 2 \
  --anchor-pack --anchor-space 3 --weak-trials 32 --weak-patches 4 --anchor-bias .05 \
  --transfer 1 --tiles 2 --tile-level 1 --tile-size 18 --tile-check 1 --polish 2 \
  --resolve-range 1 --direct --correct --ownership 2 --min-views 5 --depth-gate .0022 \
  --pixel-gate 1.0 --coherence 4 --similar .003 --normal-gate .78
```

## Rendering

The 360° orbit uses the [published Kitchen tabletop frame and crop](https://github.com/mixcafer/FlashMVS/blob/1883a6ac019c8d736dee3cbe289f01d10b48b110/tools/render_gallery.cpp#L35-L39). The crop retains 558,322 of the 3,946,894 fused vertices. The renderer draws depth-tested disks, averages nearby colors at similar depths, shades depth boundaries and downsamples from 2× resolution on each axis. Empty pixels retain the background. All camera and crop settings apply only to visualization.

## Garden preview

[Watch the 360° orbit](../docs/garden.webp) · [Inspect a single camera at full resolution](../docs/garden.jpg)

The 10-second animation moves a virtual camera around the table. All panels use the same projection. The left panel draws only the original 5,003,339 fused vertices. The center panel shows inverse camera depth on a fixed color scale. The right panel rotates normals from the source planes into the moving camera frame.

For the depth and normal panels, we reproject nearby cameras’ pre-fusion estimates at samples missed by the cloud. We combine estimates that agree in depth and average normals locally at similar depths for display. These rendering steps leave the point cloud and coverage scores unchanged.

### Single camera

We used the same Garden view as the [WishMVS example](https://github.com/weiyixue999/WishMVS/tree/77ecd109cc488742a0f475182fc26c520a0d4a34#result). All three panels come from one InstantMVS reconstruction of 185 images at 780 × 506. View 55 in our input order is `DSC08011.JPG`.

- **Point cloud** projects 5,003,339 fused vertices with their stored colors. It uses a depth buffer, a 1.25-pixel radius and 2× supersampling along each axis.
- **Depth** displays inverse camera Z from the finest pre-fusion plane estimates. We map the 1st to 99th percentiles to the Turbo palette. Warmer colors are closer. Raw depths use the input SfM coordinate scale.
- **Camera normals** show the orientations of those same planes. RGB encodes X, Y and −Z. The float data retain the original camera axes, with X right, Y down and Z forward.

For this illustration we selected a less restrictive fusion configuration to retain the background. It covered 13,246 of 13,491 disjoint reference points (98.18%) on Garden. This separate run is outside the six-scene table and the timed ETH3D results.

### Reproduce the panels

Use the same prepared inputs and executable as above. The diagnostic dump adds about 2 GiB for this scene. The [preview utility](preview.cpp) reads the input image dimensions, point cloud, camera files and plane dump. It writes three PNGs plus row-major float32 depth and XYZ normal arrays under `preview/00000055/`.

```bash
scene=/path/to/prepared/garden
out=garden-output
mkdir "$out" && ln -s "$(realpath "$scene")"/{images,cams,pair.txt} "$out/" || exit 1
./build/range98 "$out" \
  --orient 1 --motion-prior .7 --writer 2 --geometry .04 --levels 0,1,2,3,4 \
  --patch 5 --fine-search 2 --models 40 --hold --model-cost .07 --visibility .18 \
  --local 3 --calibrate 2 --envelope 1.5 --clearance .08 --anchor 2 --anchor-level 2 \
  --anchor-pack --anchor-space 3 --weak-trials 32 --weak-patches 4 --anchor-bias .05 \
  --transfer 1 --tiles 2 --tile-level 1 --tile-size 18 --tile-check 1 --polish 2 \
  --resolve-range 1 --direct --correct --ownership 2 --min-views 2 --depth-gate .004 \
  --pixel-gate 1.5 --coherence 2 --similar .005 --normal-gate .60 --dump "$out/maps"
g++ -O3 -std=c++17 -I. benchmarks/preview.cpp $(pkg-config --cflags --libs opencv4) -o preview
./preview "$out" 55
```

For a run that used the solver's `--gauge` option, also pass `--gauge` to the preview utility to restore the original depth scale.
