// Units shared by the GPU solver and host sampling tests. All exponents
// refer to powers of two in the original calibrated image.
#pragma once
#if defined(__CUDACC__)
#define IDPE_RESOLUTION __host__ __device__ __forceinline__
#else
#define IDPE_RESOLUTION inline
#endif
namespace idpe::adaptive::resolution {
struct Observation {
    int image;
    float virtualScale,fetch;
};
IDPE_RESOLUTION Observation rates(int knots,int pass,int floor) {
    int image=pass<floor?floor:pass;
    return {image,float(1<<(knots-pass)),float(1<<(knots-image))};
}
IDPE_RESOLUTION float representative(int j,int stride,int limit){
    int begin=j*stride;
    int end=begin+stride<limit?begin+stride:limit;
    return .5f*(begin+end-1);
}
IDPE_RESOLUTION float grid(float native,int exponent){
    return (native+.5f)/float(1<<exponent)-.5f;
}
}
#undef IDPE_RESOLUTION
