#pragma once
#ifdef __CUDACC__
#define RAY_INLINE __forceinline__ __device__ __host__
#else
#define RAY_INLINE inline
#endif
namespace idpe::panel {
// At most eight lanes in the old horizontal panel still need a hit.
// Divide the full warp into adjacent groups and try a run of radii at once.
RAY_INLINE unsigned nth(unsigned mask,int rank){
    for(int i=0;i<rank && i<8;i++)mask&=mask-1;
    return mask&-mask;
}
RAY_INLINE unsigned lower(int lane){
    return (1u<<lane)-1u;
}
RAY_INLINE unsigned interval(int start,int width){
    return (0xffffffffu>>(32-width))<<start;
}
RAY_INLINE int next(int r){return r<25?2*r:r+25;}
}
#undef RAY_INLINE
