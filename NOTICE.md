# Credits

InstantMVS builds on [DPE-MVS](https://github.com/M3phist0/DPE-MVS/tree/129e6530cd80ad4ab7697b1b7a8c9a305986c1a7/DPE-MVS). The original MIT copyright and permission notice for that code is included in [the Compact43 sources](engine/compact43/faithful/LICENSE) and [the shared sources](engine/fast/faithful/LICENSE). The CUDA implementations, presets, wrappers and benchmark records in this repository are research snapshots. Internal identifiers include InstantDPE and IDPE.

The Meadow, Pipes and Terrace illustrations are projections of point clouds reconstructed from the [ETH3D](https://www.eth3d.net/datasets) benchmark by Schöps et al. The Terrace runs are `upstream-terrace-04` and `compact43-terrace-01`. We thank the [ETH3D evaluation project](https://github.com/ETH3D/multi-view-evaluation) and the [DTU Robot Image Data Sets](https://roboimagedata.compute.dtu.dk/) team. Please follow the original dataset terms when obtaining or using the data.

[FlashMVS](https://github.com/mixcafer/FlashMVS) and [WishMVS](https://github.com/weiyixue999/WishMVS) are related projects. We tested InstantMVS and DPE-MVS locally and quote the separate FlashMVS benchmark with attribution. Image sizes, input formats, hardware, evaluation sets and timing boundaries differ across the projects.

The Kitchen animation shows an InstantMVS point cloud reconstructed from [Mip-NeRF 360](https://jonbarron.info/mipnerf360/) by Barron et al. The tabletop coordinate frame and crop follow the [FlashMVS gallery](https://github.com/mixcafer/FlashMVS/blob/1883a6ac019c8d736dee3cbe289f01d10b48b110/tools/render_gallery.cpp#L35-L39). We also used the FlashMVS track split and distance metric for the six-scene study.

The Garden comparison uses our reconstruction of [Mip-NeRF 360](https://jonbarron.info/mipnerf360/). The viewpoint and three-panel presentation follow the [WishMVS example](https://github.com/weiyixue999/WishMVS/tree/77ecd109cc488742a0f475182fc26c520a0d4a34#result).
