#include "chart_sampling.cuh"
// For the native uint8 source colors only. A normalized read at the true
// unnormalized sample coordinate returns a value close to I/255. Test for
// an integer lattice of 1/256 luma units before using the decoding trick.
// The phase response is device-dependent. Keep separate FP32 fallbacks.
#pragma once
namespace idpe {
__host__ __device__ inline float restoreByte(float y) {
    return nearbyintf(65280.f*y)*0x1p-8f;
}
__device__ __forceinline__ float layeredLuma(cudaTextureObject_t data,float x,float y,int layer) {
    // Negative indices encode byte layers without touching the handles.
    int j=layer^(layer>>31);
    float c=tex2DLayered<float>(data,chart_sampling::tx(x),chart_sampling::ty(y),j);
    return layer<0?restoreByte(c):c;
}
}
