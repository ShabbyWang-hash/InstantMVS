#pragma once
// Weak camera votes at fixed anchor positions. Invalid-warp penalties are
// known before visiting a patch. Three scores strictly above 1.2 force
// exactly zero probability, independent of any unknown suffix. The first
// source is deliberately exempt (curand_uniform minus FLT_EPSILON).
namespace idpe {
template<class E>
__device__ __forceinline__ void certifiedColumns(const MatrixLane& m,const Group<32>& g,
        E& ev,const DataPassHelper* h,int2 p,int pos,float4 proposal,int source,
        int count,float* work,float* result,int prefix) {
    float3 pi=effectivePlane(proposal,h->cameras_cuda[0]);
    unsigned pending=0;
    #pragma unroll
    for(int t=0;t<4;t++){
        int view=m.index(t);
        bool valid=pos>=0 && view<count;
        bool inside=valid && source==m.lane;
        if(inside)inside=!transform(pi,g_pair[view+1]).outside(p.x,p.y,h->width,h->height);
        int projected=g.at(int(inside),source);
        bool outside=valid && !projected;
        result[t]=outside || (pos<0 && !view && !m.row)?2.f:0.f;
        bool dead=__popc(m.mask8(outside))>=3 && view!=0;
        if(inside && !dead)pending|=1u<<t;
    }
    unsigned lower=(1u<<m.lane)-1u;
    #pragma unroll 1
    for(int pass=0;pass<(prefix?2:1);pass++){
        int rank[4],length=0;
        bool round=!prefix || (pass==0?m.row<prefix:m.row>=prefix);
        __syncwarp();
        #pragma unroll
        for(int t=0;t<4;t++){
            bool live=round && bool(pending&(1u<<t));
            unsigned tasks=g.vote(live);
            rank[t]=live?length+__popc(tasks&lower):-1;
            if(live)work[rank[t]]=__int_as_float(32*t+m.lane);
            length+=__popc(tasks);
        }
        __syncwarp();
        #pragma unroll 1
        for(int base=0;base<length;base+=32){
            int i=base+m.lane;
            int task=i<length?__float_as_int(work[i]):0;
            float4 plane=broadcastPlane(proposal,task&7);
            if(i<length)work[i]=ev.score((task>>3)+1,plane,h);
        }
        __syncwarp();
        #pragma unroll
        for(int t=0;t<4;t++){
            float x=rank[t]>=0?work[rank[t]]:result[t];
            result[t]=g.at(x,source);
            if(prefix && !pass){
                int bad=__popc(m.mask8(result[t]>1.2f));
                if(bad>=3 && m.index(t)!=0)pending&=~(1u<<t);
            }
        }
    }
}
}
