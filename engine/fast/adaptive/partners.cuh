// Evaluate candidate views at parent scale before promoting to child rays.
// Writes only the old per-ray view mask. No source mask is read, which
// permits all reference images to be processed in the same launch.
#pragma once
#include "ncc.cuh"
namespace idpe::adaptive {
__global__ static void partners(Geometry g,Field data,Settings s){
    Ray r=threadRay(g);
    if(!g.in(r.x,r.y))return;
    int id=r.id();
    auto p=data.plane[id];
    unsigned old=data.views[id];
    if(s.partners==1 && __popc(old)>=s.fineViews)return;
    auto& node=r.node();
    Patch<5> patch(r);
    float score[8];
    unsigned slot[8]={};
    #pragma unroll
    for(int k=0;k<8;k++)score[k]=5.f;
    #pragma unroll 1
    for(int k=0;k<node.lens.count;k++){
        auto& link=node.link[k];
        Warp H(r,p,link);
        if(!H.valid(g))continue;
        auto& b=g.nodes[link.other].lens;
        if(!b.inside(p.x/H.h.z))continue;
        float ncc=patch.score(g,link.other,H);
        float2 q=pixel(H.h);
        int u=clipped(__float2int_rn(q.x),g.w),v=clipped(__float2int_rn(q.y),g.h);
        int there=g.at(link.other,u,v);
        auto z=move(data.plane[there],q.x-u,q.y-v);
        float e=link.roundtrip(r.x,r.y,H.h,z.x);
        float dz=(z.x*H.h.z-p.x)/p.x;
        float square=sqr(e)+sqr(dz*185.f);
        float agree=1.f/(1.f+square);
        float unreliable=data.quality[there]<128?.5f:1.f;
        float w=s.partners==3?.45f:.25f;
        float cost=ncc*(1-w)+w*(1-agree);
        float shift=fabsf(g.grayAt(link.other,H.h)-r.gray());
        cost+=fminf(shift*.0025f,.16f);
        if(dz>.008f)cost+=.20f*unreliable;
        if((old>>k)&1u)cost-=.055f;
        unsigned flag=1u<<k;
        #pragma unroll
        for(int i=0;i<8;i++){
            if(cost<score[i]){
                float value=score[i];score[i]=cost;cost=value;
                unsigned temp=slot[i];slot[i]=flag;flag=temp;
            }
        }
    }
    unsigned result=0;
    #pragma unroll
    for(int i=0;i<8;i++){
        if(i<s.fineViews && (!i || score[i]<fmaxf(.50f,score[0]+.42f)))result|=slot[i];
    }
    if(result)data.views[id]=result;
}
GD int aperture(Ray r,Settings s){
    // Estimate contrast on the center and two rings at the actual scale.
    // Widen the stencil for weak evidence without crossing a strong edge
    // in one of the four cardinal directions.
    float v=r.gray(),q=0,peak=0;
    #pragma unroll
    for(int k=0;k<8;k++){
        int d=k<4?2:5;
        int x=(k%4==0)?d:(k%4==2)?-d:0;
        int y=(k%4==1)?d:(k%4==3)?-d:0;
        float a=fabsf(r.g.gray(r.ref,r.x+x,r.y+y)-v);
        peak=fmaxf(peak,a);q+=a*a;
    }
    if(peak>24)return 1;
    float target=8*sqr(s.contrast);
    return q>=target?1:q>=target*.35f?2:q>=target*.08f?3:5;
}
}
