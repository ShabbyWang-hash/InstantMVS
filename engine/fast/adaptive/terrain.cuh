// A field of local supporting tangents for a broad distribution of
// below-camera depths. Operates in the camera-derived coordinates of
// horizon.h. Fit only in areas with independently corroborated geometry.
#pragma once
#include "tangent.cuh"
#include "horizon.h"
namespace idpe::adaptive::terrain {
constexpr int bins=64;
struct Grid {
    int side;
    float pitch,scale;
    GD int index(int x,int y)const{return y*side+x;}
    GD bool inside(int x,int y)const{return unsigned(x)<unsigned(side)&&unsigned(y)<unsigned(side);}
    GD int cell(float x)const{return __float2int_rd(x/(scale*pitch)+side*.5f);}
    GD float center(int i)const{return (float(i)+.5f-.5f*side)*pitch;}
    GD int slot(float h)const{return __float2int_rd((h-.36f)*50.f);}
    GD float altitude(int k)const{return .37f+.02f*k;}
    __host__ int size()const{return side*side;}
};
struct State {
    Grid grid{};
    float4* planes=nullptr; // u and v slopes, height relative to centroid, confidence
};
__global__ void scatterHeight(Geometry g,Tiles t,Field src,Settings s,horizon::Basis b,Grid grid,
                              unsigned* hist) {
    auto r=threadRay(g);
    if(!g.in(r.x,r.y))return;
    auto& l=r.lens();
    float3 dir=l.dir(r.x,r.y);
    float incidence=-dot3(b.up,dir);
    if(incidence<.025f)return;
    auto first=src.plane[r.id()];
    float h0=b.local(l.point(r.x,r.y,first.x)).z/grid.scale;
    if(h0<.32f || h0>1.68f)return;
    auto m=check(r,src,t,s);
    if(!m.mask || m.strength<.15f)return;
    float3 X=b.local(l.point(r.x,r.y,m.rho));
    int x=grid.cell(X.x),y=grid.cell(X.y);
    if(!grid.inside(x,y))return;
    float height=X.z/grid.scale;
    int z=grid.slot(height);
    if(unsigned(z)>=bins)return;
    float w=clampf(m.strength,.1f,2.f);
    w*=__popc(m.mask)<2?.6f:1.f;
    // Repeated observations at grazing angles project to large cells.
    // Weight by incidence only up to a moderate angle.
    w*=clampf(8.f*incidence,.4f,1.f);
    int v=max(1,__float2int_rn(w*24.f));
    atomicAdd(hist+bins*grid.index(x,y)+z,v);
}
__global__ void mode(Grid g,const unsigned* hist,float4* target,int n) {
    int i=blockIdx.x*blockDim.y+threadIdx.y;
    if(i>=n)return;
    int lane=threadIdx.x;
    auto h=hist+bins*i;
    float top=0,all=0;
    int winner=-1;
    for(int j=lane;j<bins;j+=32){
        float weight=h[j];
        all+=weight;
        float total=weight+(j>0?.68f*h[j-1]:0)+(j<bins-1?.68f*h[j+1]:0);
        float rank=total/(1.f+1.5f*sqr(g.altitude(j)-1.f));
        if(rank>top){winner=j;top=rank;}
    }
    #pragma unroll
    for(int d=16;d>=1;d/=2){
        float w=__shfl_xor_sync(~0u,top,d);
        int z=__shfl_xor_sync(~0u,winner,d);
        all+=__shfl_xor_sync(~0u,all,d);
        if(w>top || (w==top && z<winner)){winner=z;top=w;}
    }
    if(lane)return;
    float sum=0,avg=0;
    if(winner>=0)for(int z=max(0,winner-2);z<=min(bins-1,winner+2);z++){
        float weight=h[z];
        sum+=weight;avg+=g.altitude(z)*weight;
    }
    float strength=clampf(sum/100.f,0,1)*sqr(sum/fmaxf(1.f,all));
    target[i]=make_float4(0,0,sum?avg/sum:1.f,strength);
}
// Estimate a local plane from adjacent modes and from a previous coarser
// approximation. Robust residuals let small slope changes survive.
__global__ void regress(Grid g,const float4* measured,const float4* prev,float4* next,
                        int n,int span,float width){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    int x=i%g.side,y=i/g.side;
    float4 prior=prev[i];
    float4 obs=measured[i];
    float height=prior.w>0?prior.z:1.f;
    float gain=0,mean=0;
    if(!(prior.w>.025f)){
        for(int v=-2;v<=2;v++)for(int u=-2;u<=2;u++){
            int a=x+u*span,b=y+v*span;
            if(!g.inside(a,b))continue;
            auto p=prev[g.index(a,b)];
            if(p.w>0){mean+=p.w*p.z;gain+=p.w;}
        }
        if(gain>0)height=mean/gain;
    }
    Equations eq;
    float uncertainty=width+g.pitch*span*.26f;
    for(int v=-2;v<=2;v++)for(int u=-2;u<=2;u++){
        int a=x+u*span,b=y+v*span;
        if(!g.inside(a,b))continue;
        int j=g.index(a,b);
        auto local=measured[j],smooth=prev[j];
        float dx=g.pitch*u*span,dy=g.pitch*v*span;
        float spatial=1.f/(1.f+.5f*float(u*u+v*v));
        float expected=height+dx*prior.x+dy*prior.y;
        float d=(local.z-expected)/uncertainty;
        float w=local.w*spatial/sqr(1.f+d*d);
        eq.add(dx,dy,local.z-height,w);
        d=(smooth.z-expected)/uncertainty;
        eq.add(dx,dy,smooth.z-height,.35f*smooth.w*spatial/(1.f+d*d));
    }
    float a,b,c;
    float reg=g.pitch*g.pitch*span*span*(.10f+.035f*eq.w);
    if(eq.w<.12f || !eq.solve(a,b,c,reg) || a*a+b*b>.8f){
        next[i]=make_float4(0,0,height,.5f*prior.w);return;
    }
    float conf=clampf(.3f*eq.w,0,1);
    // Isolated points do not justify extrapolation in all directions.
    float planarity=(eq.xx+eq.yy)/fmaxf(.01f,eq.w*sqr(g.pitch*span));
    conf*=clampf(planarity,.015f,1);
    if(obs.w>.1f && fabsf(obs.z-height-c)>3*width)conf*=.6f;
    next[i]=make_float4(a,b,height+c,conf);
}
struct Allocation {
    Buffer<float4> current;
    State build(Geometry g,Tiles t,Field in,Settings s,const horizon::Estimate& model,Runtime& time){
        Grid grid{s.gridSide,s.gridPitch,model.c};
        int n=grid.size();
        Buffer<unsigned> hist(size_t(n)*bins);hist.fill();
        Buffer<float4> obs(n),next(n);
        current.reset(n);
        scatterHeight<<<g.blocks(),dim3(32,4)>>>(g,t,in,s,model.b,grid,hist.get());
        mode<<<up(n,4),dim3(32,4)>>>(grid,hist.get(),obs.get(),n);
        time.mark("elevation",g.step);
        auto previous=obs.get();
        for(int j:{1,3,5,3,2,1,1}){
            float width=s.gridWidth;
            if(previous==obs.get())width*=3;
            regress<<<up(n,128),128>>>(grid,obs.get(),previous,next.get(),n,j,width);
            std::swap(current,next);
            previous=current.get();
        }
        time.mark("regression",g.step);
        return {grid,current.get()};
    }
};
GD bool intersect(const State& field,horizon::Estimate& model,Ray r,float initial,float confidence) {
    auto& b=model.b;
    auto& g=field.grid;
    float3 camera=b.local(r.lens().center);
    float3 dir=r.lens().dir(r.x,r.y);
    float down=-dot3(b.up,dir);
    if(down<.035f)return false;
    float x=dot3(dir,b.u),y=dot3(dir,b.v);
    float k=1.f/initial;
    float h=(camera.z+down*k)/g.scale;
    if(!(h>.55f && h<1.50f))k=(g.scale-camera.z)/down;
    float4 best{};
    float gap=FLT_MAX;
    for(int j=0;j<6;j++){
        int u=g.cell(camera.x+x*k),v=g.cell(camera.y+y*k);
        if(!g.inside(u,v))return false;
        auto p=field.planes[g.index(u,v)];
        if(p.w<confidence)return false;
        float norm=down-p.x*x-p.y*y;
        if(norm<.03f)return false;
        float offset=(p.z-p.x*g.center(u)-p.y*g.center(v))*g.scale;
        float step=(offset+p.x*camera.x+p.y*camera.y-camera.z)/norm;
        if(!(step>0))return false;
        float diff=fabsf(step-k)/g.scale;
        if(diff<gap){best=make_float4(p.x,p.y,offset,p.w);gap=diff;}
        if(diff<g.pitch*.3f)break;
        k=.70f*step+.30f*k;
    }
    if(!(gap<g.pitch*2))return false;
    model.a=best.x;model.d=best.y;model.c=best.z;
    return true;
}
}
