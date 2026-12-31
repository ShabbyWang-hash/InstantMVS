// Native multi-view photometry on a terrain surface fitted independently
// from DPE's earlier cross-camera measurements. A cell, a tangent and one
// set of offsets represent the same physical locations in every view.
#pragma once
#include "terrain.cuh"
#include "relief.h"
namespace idpe::adaptive::relief {
using terrain::Grid;
using horizon::Basis;
GD float3 linear(const Lens& l,float3 x){
    auto r=l.world;
    float a=r[0]*x.x+r[1]*x.y+r[2]*x.z;
    float b=r[3]*x.x+r[4]*x.y+r[5]*x.z;
    float c=r[6]*x.x+r[7]*x.y+r[8]*x.z;
    return vec(l.fx*a+l.cx*c,l.fy*b+l.cy*c,c);
}
GD float3 point(Grid grid,Basis b,int index,float z){
    float x=grid.center(index%grid.side),y=grid.center(index/grid.side);
    return madd(b.u,x*grid.scale,madd(b.v,y*grid.scale,madd(b.up,-z*grid.scale,b.origin)));
}
GD float reliability(Geometry coarse,Field in,float3 h,int view){
    float2 q=pixel(h);
    float step=1.f/(1<<coarse.step);
    int x=clipped(__float2int_rd((q.x+.5f)*step),coarse.w);
    int y=clipped(__float2int_rd((q.y+.5f)*step),coarse.h);
    int i=coarse.at(view,x,y);
    float error=in.plane[i].x*h.z-1.f;
    bool strong=in.quality[i]>=128;
    if(strong && error>.075f)return 0.f;
    return .25f+.75f/(1.f+sqr(error*(strong?24.f:10.f)));
}
// A half warp holds the height profile. Each participating lane owns
// a complete descriptor and streams through the same ordered cameras.
__global__ void heights(Geometry native,Geometry coarse,Field field,Grid grid,Basis b,
                        const float4* planes,float* scores,Settings s,int count){
    int index=blockIdx.x*8+threadIdx.y;
    int k=threadIdx.x;
    if(index>=count || k>=labels)return;
    int out=index*stride+k;
    float4 p=planes[index];
    scores[out]=-2.f;
    if(!(p.w>=s.gridWeight*.6f && p.z>0))return;
    auto origin=point(grid,b,index,p.z);
    auto centerX=madd(b.up,-float(k-center)*s.reliefStep*grid.scale,origin);
    float aperture=grid.pitch*grid.scale*s.reliefSize;
    auto u=scale3(madd(b.up,-p.x,b.u),aperture);
    auto v=scale3(madd(b.up,-p.y,b.v),aperture);
    Joint result;
    for(int i=0;i<native.m;i++){
        auto& l=native.nodes[i].lens;
        auto d=minus3(origin,l.center);
        auto h=linear(l,d);
        if(!native.contains(h) || !l.inside(1.f/h.z))continue;
        float cos=-dot3(d,b.up)*rsqrtf(dot3(d,d));
        if(!(cos>.06f))continue;
        float weight=sqrtf(cos)*fminf(1.f,4.f*grid.scale/h.z);
        if(s.relief>1)weight*=reliability(coarse,field,h,i);
        if(!(weight>.025f))continue;
        auto a=linear(l,u),c=linear(l,v);
        auto pos=linear(l,minus3(centerX,l.center));
        float data[size];
        bool good=true;
        #pragma unroll
        for(int t=0;t<size;t++){
            auto ray=madd(a,float((t%4)*2-3),madd(c,float((t/4)*2-3),pos));
            good&=native.contains(ray);
            data[t]=native.grayAt(i,ray);
        }
        if(good)result.add(data,weight);
    }
    scores[out]=result.score();
}
GD float sample(const float* v,float k){
    if(!(k>=0.f && k<=float(labels-1)))return -2;
    int j=min(labels-2,__float2int_rd(k));
    float a=v[j],b=v[j+1];
    return a>=-1 && b>=-1?a+(b-a)*(k-j):-2;
}
// Blur scores in physical coordinates before locating an optimum.
// A constant label would refer to a different height on each tangent.
__global__ void spatial(Grid g,const float4* planes,const float* scores,float* dst,Settings s,int n){
    int i=blockIdx.x*8+threadIdx.y,k=threadIdx.x;
    if(i>=n||k>=labels)return;
    float4 p=planes[i];int x=i%g.side,y=i/g.side;
    float score=scores[i*stride+k];
    float total=score>=-1.f?score:0,all=score>=-1.f?1:0;
    if(p.w>=s.gridWeight*.6f){
        #pragma unroll 1
        for(int t=0;t<9;t++){
            if(t==4)continue;
            int dx=t%3-1,dy=t/3-1;
            if(!g.inside(x+dx,y+dy))continue;
            int j=g.index(x+dx,y+dy);
            float4 q=planes[j];
            if(q.w<s.gridWeight*.6f)continue;
            float target=p.z+g.pitch*(p.x*dx+p.y*dy);
            float off=(target-q.z)/s.reliefStep;
            if(fabsf(off)>3)continue;
            float next=sample(scores+j*stride,k+off);
            if(next>=-1.f){
                float w=(dx*dy==0?.65f:.38f)/(1.f+.24f*off*off);
                total+=w*next;all+=w;
            }
        }
    }
    dst[i*stride+k]=all>0?total/all:-2.f;
}
__global__ void apply(Grid grid,float4* planes,const float* scores,Settings s,int count){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=count)return;
    float4 p=planes[i];
    if(p.w<s.gridWeight*.6f)return;
    float conf;
    float change=update(scores+i*stride,s.reliefPrior,s.reliefCut,s.reliefMix,conf);
    p.z+=change*s.reliefStep;
    if(s.relief==4){
        float evidence=scores[i*stride+center];
        if(evidence>=-1.f && evidence<.05f && conf<.05f)p.w*=.42f;
    }
    planes[i]=p;
}
inline void refine(Geometry native,Geometry g,Field field,terrain::State surface,Basis b,Settings s,Runtime& time){
    auto grid=surface.grid;
    int n=grid.size();
    Buffer<float> score(size_t(n)*stride),other;
    auto threads=dim3(16,8);
    heights<<<up(n,8),threads>>>(native,g,field,grid,b,surface.planes,score.get(),s,n);
    CUDA(cudaGetLastError());time.mark("photometric_height",g.step);
    if(s.relief>=3){
        other.reset(size_t(n)*stride);
        spatial<<<up(n,8),threads>>>(grid,surface.planes,score.get(),other.get(),s,n);
        CUDA(cudaGetLastError());std::swap(other,score);
    }
    apply<<<up(n,128),128>>>(grid,surface.planes,score.get(),s,n);
    CUDA(cudaGetLastError());time.mark("terrain_update",g.step);
}
}
