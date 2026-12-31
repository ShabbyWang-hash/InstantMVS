// The center of a weak patch is assigned the constant cost 2 when integer
// division by five gives zero. The remaining eight patches are still active.
#pragma once
#ifdef __CUDACC__
#define APERTURE_INLINE __host__ __device__ __forceinline__
#else
#define APERTURE_INLINE inline
#endif
namespace idpe::aperture {
APERTURE_INLINE int group(int radius){return int(radius/5!=0);}
APERTURE_INLINE int offset(int n,int part,int rank){return part?n-1-rank:rank;}
}
#undef APERTURE_INLINE
