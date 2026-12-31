#pragma once
#include "scene.h"
#include "pictures.cuh"
#include <cuda_fp16.h>
#include <array>
#include <memory>
#include <chrono>
#include <iostream>
#include <cstdint>
namespace idpe::focus {
#define FD __device__ __forceinline__
#define FB __host__ __device__ __forceinline__
constexpr unsigned full=0xffffffffu;
constexpr int maxima=3;
FB int ceilDiv(int n,int k){return (n+k-1)/k;}
FB float sq(float x){return x*x;}
FB float clamp(float x,float a,float b){return fminf(b,fmaxf(a,x));}
FB float3 plus(float3 a,float3 b,float s=1){
    return make_float3(a.x+s*b.x,a.y+s*b.y,a.z+s*b.z);
}
FB float3 mul(float3 a,float b){return make_float3(a.x*b,a.y*b,a.z*b);}
FB float dot(float3 a,float3 b){return a.x*b.x+a.y*b.y+a.z*b.z;}
FB float norm(float3 a){return sqrtf(dot(a,a));}
FB float3 unit(float3 a){return mul(a,1.f/fmaxf(norm(a),1.e-15f));}
FB float2 xy(float3 h){return {h.x/h.z,h.y/h.z};}
FB float3 line(float x,float y,float3 a,float3 b,float3 c){
    return plus(plus(c,a,x),b,y);
}
FB float at(float3 p,float x,float y){return p.x+x*p.y+y*p.z;}
FB float3 move(float3 p,float x,float y){return {at(p,x,y),p.y,p.z};}
FD float sum(float v){
    #pragma unroll
    for(int i=16;i;i/=2)v+=__shfl_xor_sync(full,v,i);
    return v;
}
FD float high(float v){
    #pragma unroll
    for(int i=16;i;i/=2)v=fmaxf(v,__shfl_xor_sync(full,v,i));
    return v;
}
struct Link {
    float3 a,b,c,t;
    float low,high;
    int other;
    FB float3 project(float x,float y,float r)const{return plus(line(x,y,a,b,c),t,r);}
    FB bool legal(float3 h,float rho)const{
        return h.z>0 && rho>=low*h.z && rho<=high*h.z;
    }
    FB float2 velocity(float3 h)const{
        auto q=xy(h);
        return {(t.x-t.z*q.x)/h.z,(t.y-t.z*q.y)/h.z};
    }
    // The other chart models rho' = f.x + f.y(u-ox) + f.z(v-oy).
    // Substitution into rho' = rho / h.z gives one scalar linear solve.
    FB float3 transport(float3 f,float ox,float oy,float x,float y)const{
        float3 n={f.y,f.z,at(f,-ox,-oy)};
        float den=1-dot(n,t);
        if(fabsf(den)<1.e-5f)return {};
        return {dot(n,line(x,y,a,b,c))/den,dot(n,a)/den,dot(n,b)/den};
    }
};
struct Eye {
    float3 a,b,c,origin;
    float lo,hi,focal;
    int count;
    Link pair[MAX_IMAGES];
    FB bool inside(float3 p)const{
        return p.x>=lo && p.x<=hi && sq(p.y)+sq(p.z)<sq(12*p.x/focal);
    }
    FB float3 world(float x,float y,float rho)const{return plus(origin,line(x,y,a,b,c),1.f/rho);}
};
struct Rig {
    int w,h,m;
    const Eye* eyes;
    cudaTextureObject_t level[5];
    FD bool contains(float2 p,float margin=0)const{
        return p.x>=margin && p.y>=margin && p.x<w-1-margin && p.y<h-1-margin;
    }
    FD float gray(int j,float x,float y,int l)const{
        float d=1.f/(1<<l);
        float value=tex2DLayered<float>(level[l],(x+.5f)*d,(y+.5f)*d,j);
        return l?value:255.f*value;
    }
};
struct Grid {
    int nx,ny,m,pitch,w,h;
    FB int size()const{return nx*ny*m;}
    FB int id(int x,int y,int ref)const{return (ref*ny+y)*nx+x;}
    FB int ref(int i)const{return i/(nx*ny);}
    FB float x(int i)const{return fminf(float(w-1),(i%nx+.5f)*pitch-.5f);}
    FB float y(int i)const{return fminf(float(h-1),((i/nx)%ny+.5f)*pitch-.5f);}
    FB bool has(int x,int y)const{return unsigned(x)<nx && unsigned(y)<ny;}
};
struct Chart {
    float3 p;     // normalized inverse depth and slopes at the grid center
    float score;  // support from the current measurement
    unsigned mask;
    float confidence,step,contrast;
};
static_assert(sizeof(Chart)==32);
struct Bank {Chart c[maxima];};
struct Controls {
    int pitch=24,views=5,bins=128,peaks=3,search=3,passes=3,neighbors=1;
    int stride=2,threads=12,writer=2,minVotes=1,evidence=0;
    float regularizer=.02f,slope=.20f,accept=.38f,range=1.f;
    int pool=0,storage=16,slab=0;
    float common=.75f,tilt=0;
    unsigned seed=123;
    bool verify=false,profile=false;
};
struct Clock {
    using Time=std::chrono::steady_clock;
    Time::time_point started=Time::now(),previous=started;
    bool active=false;
    void mark(const char* name,int level=-1){
        CUDA(cudaGetLastError());
        if(!active)return;
        CUDA(cudaDeviceSynchronize());
        auto now=Time::now();
        std::cout<<"stage "<<level<<" "<<name<<" "<<std::chrono::duration<double>(now-previous).count()<<std::endl;
        previous=now;
    }
};
}
