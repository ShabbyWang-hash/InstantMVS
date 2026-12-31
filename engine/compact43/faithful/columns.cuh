// Compact the in-bounds entries of a weak 8 x C proposal table before
// visiting the remote patches. Each original row keeps its own place in
// the cost distribution, even when a repeated anchor can reuse a score.
#pragma once
namespace idpe {
template<int Cameras,class E>
__device__ __forceinline__ void projectionColumns(const MatrixLane& m,const Group<32>& g,
        E& ev,const DataPassHelper* h,int2 p,int pos,float4 proposal,int source,
        int count,float* work,float* result) {
    int rank[Cameras/4];
    int length=0;
    unsigned lower=(1u<<m.lane)-1u;
    float3 pi=effectivePlane(proposal,h->cameras_cuda[0]);
    #pragma unroll
    for(int t=0;t<Cameras/4;t++) {
        int view=m.index(t);
        bool live=pos>=0 && source==m.lane && view<count;
        if(live) {
            auto H=transform(pi,g_pair[view+1]);
            live=!H.outside(p.x,p.y,h->width,h->height);
        }
        unsigned rows=g.vote(live);
        rank[t]=live?length+__popc(rows&lower):-1;
        if(live)work[rank[t]]=__int_as_float(32*t+m.lane);
        length+=__popc(rows);
    }
    __syncwarp();
    // Store the result at the rank that held its work item. No other
    // lane consumes this word until the second warp barrier.
    #pragma unroll 1
    for(int base=0;base<length;base+=32){
        int i=base+m.lane;
        int k=i<length?__float_as_int(work[i]):0;
        float4 plane=broadcastPlane(proposal,k&7);
        if(i<length)work[i]=ev.score((k>>3)+1,plane,h);
    }
    __syncwarp();
    #pragma unroll
    for(int t=0;t<Cameras/4;t++){
        int j=m.index(t);
        float x=rank[t]>=0?work[rank[t]]:2.f;
        x=g.at(x,source);
        // Upstream's invalid score table starts with 2 followed by zeros.
        result[t]=pos>=0&&j<count?x:float(!j&&!m.row)*2.f;
    }
}
}
