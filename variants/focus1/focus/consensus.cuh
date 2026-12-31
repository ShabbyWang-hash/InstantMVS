#pragma once
#include "optics.cuh"
namespace idpe::focus {
// Independent surface hypotheses are compared in inverse-depth coordinates
// after transporting the peer tangent. This validation never reads a dense
// depth map. A peer contributes at most once, even if several peaks agree.
struct Agreement {
    float total=0,average=0;int count=0;
    unsigned mask=0;
};
FD Agreement crossCheck(Rig rig,Grid grid,int i,Chart a,const Bank* candidates,Controls cfg){
    int ref=grid.ref(i);
    float x=grid.x(i),y=grid.y(i);
    const Eye& eye=rig.eyes[ref];
    Agreement result;
    int views=min(eye.count,cfg.views);
    #pragma unroll 1
    for(int j=0;j<views;j++){
        const auto& cam=eye.pair[j];
        auto h=cam.project(x,y,a.p.x);
        float2 q=xy(h);
        if(!cam.legal(h,a.p.x)||!rig.contains(q))continue;
        int u=int((q.x+.5f)/grid.pitch),v=int((q.y+.5f)/grid.pitch);
        int k=grid.id(u,v,cam.other);
        auto vel=cam.velocity(h);
        float d2=vel.x*vel.x+vel.y*vel.y;
        float best=0,change=0;
        #pragma unroll
        for(int b=0;b<maxima;b++){
            auto other=candidates[k].c[b];
            if(other.p.x<=0 || other.score<.08f)continue;
            float3 t=cam.transport(other.p,grid.x(k),grid.y(k),x,y);
            if(!eye.inside(t))continue;
            float err=t.x-a.p.x;
            float scalar=cfg.range*(1.5f+.1f*grid.pitch);
            float distortion=d2*sq(err/scalar)+sq(err/(cfg.range*a.p.x*.008f));
            float w=clamp(other.score,0,1)/(1+distortion);
            if(w>best){best=w;change=err;}
        }
        if(best>.135f){
            result.total+=best;
            result.average+=change*best;
            result.count++;
            result.mask|=1u<<j;
        }
    }
    return result;
}
__global__ void select(Rig rig,Grid grid,const Bank* data,Chart* accepted,Controls cfg){
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i>=grid.size())return;
    Chart best{};float maxscore=-10;
    for(int j=0;j<cfg.peaks;j++){
        auto a=data[i].c[j];
        if(a.p.x<=0 || a.score<.025f)continue;
        auto z=crossCheck(rig,grid,i,a,data,cfg);
        float score=a.score+.28f*log1pf(z.total)+.025f*__popc(a.mask&z.mask);
        if(score<=maxscore)continue;
        if(z.count<cfg.minVotes || score<cfg.accept)continue;
        a.p.x+=z.average/(1+z.total);
        a.confidence=score;
        a.mask=z.mask;
        best=a;maxscore=score;
    }
    accepted[i]=best;
}
}
