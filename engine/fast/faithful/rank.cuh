// Select a set bit in ascending order. Callers mask out ranks at or above
// population before dereferencing the selected camera. The returned lane
// is always in range for unconditionally executed warp operations.
#pragma once
#ifdef __CUDACC__
#define RANK_INLINE __host__ __device__ __forceinline__
#else
#define RANK_INLINE inline
#endif
namespace idpe {
template<int Cameras=16>
RANK_INLINE int sourceAtRank(unsigned m,int rank){
    static_assert(Cameras>0 && Cameras<=32);
    int first=0;
    #pragma unroll
    for(int step=Cameras>16?16:8;step;step>>=1) {
        unsigned lower=m&((1u<<step)-1u);
#ifdef __CUDA_ARCH__
        int n=__popc(lower);
#else
        int n=__builtin_popcount(lower);
#endif
        if(rank>=n){
            first+=step;m>>=step;rank-=n;
        }
    }
    return first;
}
}
#undef RANK_INLINE
