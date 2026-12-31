// In geometric refinement only the positive-weight camera columns
// contribute. Keep increasing source order while removing finite zeros.
#pragma once
#include "rank.cuh"
namespace idpe {
// The 15 camera draws with replacement can never give positive weight
// to more than 15 cameras. Each half warp therefore has enough columns
// even for 31 input partners. Preserve the order of the retained terms.
template<int Cameras,class E>
__device__ __forceinline__ float2 fitAndCurrent(E& ev,DataPassHelper* h,int2 p,int idx,
                                             float4 a,float wt,float norm,unsigned mask) {
    int lane=threadIdx.x&31,col=lane&15;
    int j=Cameras<=16?col:sourceAtRank<Cameras>(mask,col);
    auto b=h->fit_plane_hypotheses_cuda[idx];
    float z=ComputeDepthfromPlaneHypothesis(h->cameras_cuda[0],b,p);
    bool fit=(b.x!=0 || b.y!=0 || b.z!=0) && z>=h->params->depth_min && z<=h->params->depth_max;
    float weight=__shfl_sync(~0u,wt,j);
    if constexpr(Cameras>16)if(col>=__popc(mask))weight=0;
    float4 q=lane<16?a:b;
    float val=0;
    if(weight && (lane<16 || fit)){
        val=ev.score(j+1,q,h);
        if(h->params->geom_consistency)val+=h->params->geom_factor*ComputeGeomConsistencyCost(p,j+1,q,h);
    }
    float sum=0;
    #pragma unroll
    for(int k=0;k<16;k++)sum+=__shfl_sync(~0u,weight*val,k,16);
    float left=__shfl_sync(~0u,sum,0)/norm;
    float right=__shfl_sync(~0u,sum,16)/norm;
    return make_float2(left,fit?right:FLT_MAX);
}
}
