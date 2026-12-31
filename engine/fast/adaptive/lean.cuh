// Low-storage native refinement. A single ray owns the parent competition,
// all its central NCC statistics and the local epipolar bracket.
#pragma once
#include "ncc.cuh"
namespace idpe::adaptive {
struct Parent {
    float4 p;
    float distance;
    int id;
    GD Parent():distance(FLT_MAX),id(-1){}
    GD void offer(Ray r,Geometry h,Field f,int k,float luma) {
        int dx=(k&1)*(2*(r.x&1)-1),dy=(k>>1)*(2*(r.y&1)-1);
        int x=(r.x>>1)+dx,y=(r.y>>1)+dy;
        if(!h.in(x,y))return;
        int i=h.at(r.ref,x,y);
        if(i==id)return;
        float a=h.gray(r.ref,x,y);
        float4 q=f.plane[i];
        float cost=fminf(30.f,fabsf(luma-a))+8.f*fminf(1.f,q.w)+2.5f*(abs(dx)+abs(dy));
        if(cost<distance && legal(r,lift(q,.5f*r.x-.25f-x,.5f*r.y-.25f-y))) {
            distance=cost;p=lift(q,.5f*r.x-.25f-x,.5f*r.y-.25f-y);id=i;
        }
    }
};
struct Triple {
    float lo=0,mid=0,hi=0,weight=0;
    GD void accumulate(float a,float b,float c,float w){
        lo+=a*w;mid+=b*w;hi+=c*w;weight+=w;
    }
};
template<int Views>
__global__ void leanLift(Geometry g,Geometry h,Field coarse,Field out,Settings s){
    Ray r=threadRay(g);
    if(!g.in(r.x,r.y))return;
    float luma=r.gray();
    Parent source;
    #pragma unroll
    for(int k=0;k<4;k++)source.offer(r,h,coarse,k,luma);
    if(source.id<0){
        source.id=h.at(r.ref,r.x>>1,r.y>>1);
        source.p=face(coarse.plane[source.id].x);
    }
    auto p=source.p;
    int q=coarse.quality[source.id];
    unsigned mask=coarse.views[source.id];
    unsigned eligible=mask?mask:(1u<<min(Views,r.lens().count))-1u;
    float step=.7f*pitch(r,__ffs(eligible)-1,p.x);
    int space=s.fineSpace;
    Patch<3> patch(r,space,luma);
    bool update=s.fineSearch && !(s.tileMode==3 && q==118) && !(s.hold && q==124) && !(s.support && q==123);
    Triple vote;
    #pragma unroll 1
    for(int k=0;k<Views;k++){
        if(!eligible)break;
        int slot=__ffs(eligible)-1;
        eligible&=eligible-1;
        auto& pair=r.node().link[slot];
        Warp warp(r,p,pair);
        float mid=patch.score(g,pair.other,warp,space);
        if(!update){
            vote.accumulate(mid,mid,mid,1.f);
            continue;
        }
        auto z=warp.h;
        warp.h=madd(pair.shift,-step,z);
        float neg=patch.score(g,pair.other,warp,space);
        warp.h=madd(pair.shift,step,z);
        float pos=patch.score(g,pair.other,warp,space);
        float weight=1.f/(.23f+fminf(mid,fminf(neg,pos)));
        vote.accumulate(neg,mid,pos,weight);
    }
    float iv=1.f/vote.weight;
    float cost=vote.mid*iv;
    if(update){
        float a=vote.lo*iv,b=vote.hi*iv;
        float curvature=a+b-2*cost;
        float dx=0.f;
        if(curvature>.022f && cost<=fminf(a,b))
            dx=clampf(.5f*(a-b)/curvature,-.5f,.5f);
        else if(fminf(a,b)+.04f<cost && fminf(a,b)<.68f){
            dx=a<b?-1.f:1.f;
            cost=fminf(a,b);
        }
        float rho=p.x+step*dx;
        if(r.lens().inside(rho))p.x=rho;
    }
    p.w=cost;
    out.set(r.id(),p,mask,q);
}
inline void fastLift(const Geometry& g,const Geometry& h,Field coarse,Field out,Settings s){
    if(s.fineViews==1)leanLift<1><<<g.blocks(),dim3(32,4)>>>(g,h,coarse,out,s);
    else if(s.fineViews==2)leanLift<2><<<g.blocks(),dim3(32,4)>>>(g,h,coarse,out,s);
    else leanLift<3><<<g.blocks(),dim3(32,4)>>>(g,h,coarse,out,s);
    CUDA(cudaGetLastError());
}
}
