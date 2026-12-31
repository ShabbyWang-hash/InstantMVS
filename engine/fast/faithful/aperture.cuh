#pragma once
#include "aperture.h"
namespace idpe::aperture {
__device__ unsigned population[2];
// After neighbor construction and plane fitting the nearest-strong index
// buffer is dead. Pack the two disjoint weak subsets from opposite ends.
// A warp reserves at most two runs, preserving local x order within each.
__global__ void split(int n,DataPassHelper* h){
    int idx=blockIdx.x*blockDim.x+threadIdx.x;
    if(idx>=n || h->weak_info_cuda[idx]!=WEAK)return;
    int side=group(h->radius_cuda[idx]);
    unsigned peers=__match_any_sync(__activemask(),side);
    int lane=threadIdx.x&31,first=__ffs(peers)-1;
    unsigned start=0;
    if(lane==first)start=atomicAdd(&population[side],__popc(peers));
    int rank=__shfl_sync(peers,start,first)+__popc(peers&((1u<<lane)-1u));
    static_assert(sizeof(short2)==sizeof(int));
    reinterpret_cast<int*>(h->weak_nearest_strong)[offset(n,side,rank)]=idx;
}
inline void partition(int n,DataPassHelper* h){
    void* p;
    CUDA(cudaGetSymbolAddress(&p,population));
    CUDA(cudaMemsetAsync(p,0,sizeof(population)));
    split<<<(n+255)/256,256>>>(n,h);
}
}
