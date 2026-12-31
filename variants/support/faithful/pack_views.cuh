// In geometric refinement only the positive-weight camera columns
// contribute. Keep increasing source order while removing finite zeros.
#pragma once
namespace idpe {
__device__ __forceinline__ int sourceAtRank(unsigned m,int col) {
    // Binary rank select on the 16-bit set. Each step chooses the half
    // containing the specified bit, keeping all lanes in lockstep.
    int first=0;
    #pragma unroll
    for(int step=8;step;step>>=1) {
        int n=__popc(m&((1u<<step)-1));
        if(col>=n){
            first+=step;m>>=step;col-=n;
        }
    }
    return first;
}
// The camera count is at most 16 in this kernel. Evaluate the current
// hypothesis in the first half warp and the fit in the second. The fit
// may still lose to the propagation winner after both costs are known.
template<class E>
__device__ __forceinline__ float2 fitAndCurrent(E& ev,DataPassHelper* h,int2 p,int idx,
                                             float4 a,float wt,float norm) {
    int lane=threadIdx.x&31,j=lane&15;
    auto b=h->fit_plane_hypotheses_cuda[idx];
    float z=ComputeDepthfromPlaneHypothesis(h->cameras_cuda[0],b,p);
    bool fit=(b.x!=0 || b.y!=0 || b.z!=0) && z>=h->params->depth_min && z<=h->params->depth_max;
    float weight=__shfl_sync(~0u,wt,j);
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
