#pragma once
#include "marginal.h"
namespace idpe::adaptive::visibility {
struct Footprint {
    Geometry native;
    cudaTextureObject_t level[3];
    GD static int stride(int i){return 1<<(2*i);}
    GD float intensity(int i,int view,float x,float y)const{
        float u=(x+.5f)/stride(i),v=(y+.5f)/stride(i);
        return tex2DLayered<float>(level[i],u,v,view);
    }
    GD bool contains(int i,float x,float y)const{
        int s=stride(i);
        return x>=.5f*s-.5f && y>=.5f*s-.5f &&
               x<(up(native.w,s)-.5f)*s-.5f && y<(up(native.h,s)-.5f)*s-.5f;
    }
};
GD float reduce(unsigned mask,float a){
    #pragma unroll
    for(int i=1;i<=8;i*=2)a+=__shfl_xor_sync(mask,a,i,16);
    return a;
}
GD float normalize(unsigned mask,float x){
    float d=x-reduce(mask,x)*.0625f;
    return d*rsqrtf(reduce(mask,d*d)+36.f);
}
struct Reference {
    float x,y;
    int ref,dx,dy;
    unsigned mask;
    float values[3];
    GD bool init(Footprint f,int view,float u,float v){
        x=u;y=v;ref=view;
        int lane=threadIdx.x&15;
        mask=65535u<<(threadIdx.x&16);
        dx=2*(lane&3)-3;dy=2*(lane>>2)-3;
        if(!__all_sync(mask,f.contains(2,x+16*dx,y+16*dy)))return false;
        #pragma unroll
        for(int l=0;l<3;l++){
            float a=x+f.stride(l)*dx,b=y+f.stride(l)*dy;
            values[l]=normalize(mask,f.intensity(l,ref,a,b));
        }
        return true;
    }
    GD Marginal evaluate(Footprint f,Surface surface)const{
        auto& node=f.native.nodes[ref];
        auto& lens=node.lens;
        auto p=surface.inverse(lens,x,y);
        auto X=lens.point(x,y,p.x);
        auto n=normal(surface.form);
        Marginal terms;
        int used=0;
        #pragma unroll 1
        for(int j=0;j<lens.count && used<4;j++){
            auto& rel=node.link[j];
            auto z=rel.project(x,y,p.x);
            if(!f.native.contains(z))continue;
            auto& other=f.native.nodes[rel.other].lens;
            if(!other.inside(p.x/z.z))continue;
            auto back=minus3(other.center,X);
            if(dot3(n,back)<.08f*sqrtf(dot3(back,back)))continue;
            ++used;
            bool valid=true;
            float dot=0;
            #pragma unroll
            for(int l=0;l<3;l++){
                float a=dx*f.stride(l),b=dy*f.stride(l);
                float rho=p.x+a*p.y+b*p.z;
                auto h=rel.project(x+a,y+b,rho);
                auto q=pixel(h);
                bool inside=rho>0 && h.z>0 && f.contains(l,q.x,q.y);
                valid&=inside;
                float val=inside?f.intensity(l,rel.other,q.x,q.y):0.f;
                dot+=values[l]*normalize(mask,val);
            }
            if(__all_sync(mask,valid))terms.add(reduce(mask,dot)/3.f);
        }
        return terms;
    }
};
// Preserve the input score for the winning plane. The likelihood determines
// the preferred chart but does not create new independent geometric votes.
__global__ void reconsider(Geometry g,Lattice grid,const Surface* planes,const List* lists,
                           Winner* selected,Footprint f,Settings s){
    int x=2*blockIdx.x+(threadIdx.x>>4),y=4*blockIdx.y+threadIdx.y,ref=blockIdx.z;
    if(!grid.in(x,y))return;
    int i=grid.tile(ref,x,y);
    const auto& order=lists[i];
    if(order.a[1].index<0)return;
    auto r=grid.at(g,ref,x,y);
    int step=1<<g.step;
    Reference data;
    if(s.surfaceEvidence>1&&!data.init(f,ref,(r.x+.5f)*step-.5f,(r.y+.5f)*step-.5f))return;
    Winner winner{-1,0.f};
    float peak=-FLT_MAX;
    #pragma unroll 1
    for(int j=0;j<s.surfaceCandidates;j++){
        auto candidate=order.a[j];
        if(candidate.index<0)break;
        auto a=planes[candidate.index];
        const auto& l=r.lens();
        auto p=a.inverse(l,r.x,r.y);
        auto d=minus3(l.point(r.x,r.y,p.x),normal(a.center));
        float evidence=support(a.stats.x,dot3(d,d),sqr(a.center.w));
        if(s.surfaceEvidence>1){
            auto terms=data.evaluate(f,a);
            if(!terms.count)continue;
            evidence+=s.surfaceEvidence==2?terms.reference():terms.score();
        }
        float value=logf(candidate.score)+s.surfaceWeight*evidence;
        if(value>peak){peak=value;winner=candidate;}
    }
    if(!(threadIdx.x&15)&&winner.index>=0)selected[i]=winner;
}
}
