#pragma once
#include "tangent.cuh"
#include "atlas.h"
// Build a finite surface map from independently agreeing depth measurements.
// Store residual height and slopes in a common world-space chart. Correct
// each chosen plane only after all the camera votes have been combined.
namespace idpe::adaptive::atlas {
struct Frame {
    float3 u,v,o;
    float step;
    GD float2 xy(float3 X)const{
        auto d=minus3(X,o);
        return make_float2(mid+dot3(d,u)/step,mid+dot3(d,v)/step);
    }
};
__global__ void frames(const Surface* planes,Frame* dst,Settings s){
    int i=threadIdx.x;
    if(i>=s.models)return;
    auto a=planes[i];
    auto n=normal(a.form);
    auto u=unit(cross3(n,fabsf(n.z)<.85f?upAxis(2):upAxis(1)));
    float step=fmaxf(1.e-6f,fmaxf(.002f*a.stats.y,a.center.w/s.atlasScale));
    dst[i]={u,cross3(n,u),normal(a.center),step};
}
GD void deposit(Moment* d,Moment v){
    atomicAdd(&d->w,v.w);atomicAdd(&d->x,v.x);atomicAdd(&d->y,v.y);
    atomicAdd(&d->z,v.z);atomicAdd(&d->zz,v.zz);atomicOr(&d->views,v.views);
}
__global__ void accumulate(Geometry g,const Measure* all,const Surface* planes,const Frame* frame,Moment* dst,Settings s){
    int ref=blockIdx.z;
    int stride=s.atlasStride;
    int x=(blockIdx.x*blockDim.x+threadIdx.x)*stride+(ref%stride);
    int y=(blockIdx.y*blockDim.y+threadIdx.y)*stride+((ref/stride)%stride);
    if(!g.in(x,y))return;
    Ray r{g,x,y,ref};
    auto m=all[r.id()];
    if(!m.mask || !(m.strength>.18f) || !r.lens().inside(m.rho))return;
    auto X=r.lens().point(x,y,m.rho);
    auto dir=unit(minus3(r.lens().center,X));
    int first=-1;
    float best=0;
    #pragma unroll 1
    for(int k=0;k<s.models;k++){
        auto p=planes[k];
        float cos=dot3(dir,normal(p.form));
        float a=p.dist(X)*m.rho/(2.25f*s.distance);
        if(!(cos>.06f && p.center.w>0 && fabsf(a)<1.f))continue;
        auto b=minus3(X,normal(p.center));
        float rr=dot3(b,b)/sqr(p.center.w);
        if(rr>18.f)continue;
        float score=(1.f-a*a)*fminf(1.f,cos*3.f)/(1.f+.035f*rr);
        if(score>best){best=score;first=k;}
    }
    if(first<0)return;
    auto f=frame[first];
    float2 uv=f.xy(X);
    if(!(uv.x>=0 && uv.x<side-1 && uv.y>=0 && uv.y<side-1))return;
    int u=__float2int_rn(uv.x),v=__float2int_rn(uv.y);
    float height=planes[first].dist(X)/f.step;
    auto payload=Moment::contribution(uv.x-u,uv.y-v,height,best*m.strength*.72f,ref);
    if(payload.w)deposit(dst+first*cells+v*side+u,payload);
}
__global__ void decode(const Moment* m,Cell* c){
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    c[i]=m[i].read();
}
__global__ void smooth(const Cell* c,Chart* dst,float prior){
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    dst[i]=fit(c+(i/cells)*cells,i%side,(i/side)%side,prior);
}
struct View {
    const Chart* charts;
    const Frame* frames;
    GD Chart at(int k,float3 point)const{
        auto uv=frames[k].xy(point);
        return sample(charts+cells*k,uv.x,uv.y);
    }
    GD float weight(int k,float3 X,float gamma)const{
        auto q=at(k,X);
        return 1.f-gamma*(1.f-sat(q.w*1.45f));
    }
    GD void correct(int k,Ray r,const Surface& p,float4& v,Settings s)const{
        auto d=r.lens().dir(r.x,r.y);
        auto X=r.lens().point(r.x,r.y,v.x);
        auto q=at(k,X);
        if(q.w<.035f)return;
        float alpha=s.atlasAmount*sat(1.7f*q.w);
        auto f=frames[k];
        float3 n=madd(f.u,-q.a*alpha,madd(f.v,-q.b*alpha,normal(p.form)));
        float den=dot3(n,d)/v.x+alpha*q.c*f.step;
        if(fabsf(den)*v.x<.08f)return;
        float rho=dot3(n,d)/den;
        if(!(fabsf(rho-v.x)<.025f*v.x && r.lens().inside(rho)))return;
        float a=dot3(n,r.lens().rotate(1.f/r.lens().fx,0,0))/den;
        float b=dot3(n,r.lens().rotate(0,1.f/r.lens().fy,0))/den;
        auto next=make_float4(rho,a,b,v.w);
        if(legal(r,next))v=next;
    }
};
struct Storage {
    Buffer<Frame> f;
    Buffer<Chart> c;
    void build(Geometry g,const Measure* samples,const Surface* planes,Settings s){
        int size=cells*s.models;
        static_assert(cells%128==0);
        f.reset(s.models);c.reset(size);
        Buffer<Moment> temp(size);temp.fill();
        Buffer<Cell> data(size);
        frames<<<1,64>>>(planes,f.get(),s);
        dim3 grid(up(g.w,32*s.atlasStride),up(g.h,4*s.atlasStride),g.m);
        accumulate<<<grid,dim3(32,4)>>>(g,samples,planes,f.get(),temp.get(),s);
        decode<<<size/128,128>>>(temp.get(),data.get());
        smooth<<<size/128,128>>>(data.get(),c.get(),s.atlasPrior);
        CUDA(cudaGetLastError());
    }
    View view()const{return {c.get(),f.get()};}
};
}
