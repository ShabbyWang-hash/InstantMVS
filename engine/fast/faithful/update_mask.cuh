// One mask shared by the expensive kernels during a camera visit.
// All pixels retain the initial photometric cost and support metadata.
#pragma once
#include "update_grid.h"
namespace idpe::updates {
__device__ __constant__ const unsigned char* activeSites;
__device__ __forceinline__ bool compute(int idx) {
    return !activeSites || activeSites[idx]!=0;
}
inline void select(const unsigned char* values) {
    CUDA(cudaMemcpyToSymbol(activeSites,&values,sizeof(values)));
}
__global__ void snapshot(Domain d,Maps current,Maps previous,uchar* chosen,unsigned* stats) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    bool active=i<d.w*d.h && d.active(i);
    unsigned set=__ballot_sync(0xffffffffu,active);
    if(!(threadIdx.x&31))atomicAdd(stats,__popc(set));
    if(i>=d.w*d.h)return;
    chosen[i]=active;
    previous.plane[i]=current.plane[i];
    previous.state[i]=current.state[i];
    previous.views[i]=current.views[i];
}
__global__ void restore(int n,Maps current,Maps previous,const uchar* chosen,float* depth) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n||chosen[i])return;
    auto p=previous.plane[i];
    current.plane[i]=p;
    current.state[i]=previous.state[i];
    current.views[i]=previous.views[i];
    depth[i]=p.w;
}
}
