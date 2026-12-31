# Mip-NeRF 360 point clouds

The [Kitchen animation](../docs/kitchen.webp) shows a toy bulldozer reconstructed from 279 calibrated images. We ran the same two configurations across six [Mip-NeRF 360](https://jonbarron.info/mipnerf360/) scenes. The gallery configuration trades coverage for cleaner edges. Both runs used a shared GPU, so we omit timings.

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

To reproduce the gallery configuration with an existing [DPE-MVS scene](../docs/quick-start.md), run these commands from the repository root. Choose a new output directory.

```bash
python3 build.py range98 -j 4
scene=/path/to/prepared/scene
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
