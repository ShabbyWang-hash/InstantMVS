#pragma once
#include "histogram.h"
#include "photos.cuh"
namespace idpe::adaptive::histogram {
struct Bin {
    unsigned long long weight,cameras;
};
struct Model {
    const float* probability=nullptr;
    GD float get(int plane,float3 c)const{
        return probability[plane*cells+bin(c.x,c.y,c.z)];
    }
};
__global__ void accumulate(Geometry g,const Measure* ties,const Surface* planes,
                            PlanarColor src,Settings s,Bin* bins,unsigned long long* totals){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    constexpr int stride=3;
    int ref=blockIdx.z;
    int cols=(g.w+stride-1)/stride;
    int x=stride*(i%cols)+ref%stride,y=stride*(i/cols)+(ref/stride)%stride;
    if(!g.in(x,y))return;
    Ray r{g,x,y,ref};
    Measure m=ties[r.id()];
    if(!m.mask || !(m.strength>.17f) || !r.lens().inside(m.rho))return;
    float3 X=r.lens().point(x,y,m.rho);
    auto look=unit(minus3(r.lens().center,X));
    int index=-1;
    float best=0;
    #pragma unroll 1
    for(int k=0;k<s.models;k++){
        auto a=planes[k];
        if(a.center.w<=0)continue;
        float e=a.dist(X)*m.rho/(1.75f*s.distance);
        float cos=dot3(look,normal(a.form));
        if(fabsf(e)>=1.f || cos<=.08f)continue;
        auto b=minus3(X,normal(a.center));
        float rr=dot3(b,b)/sqr(a.center.w);
        if(rr>16)continue;
        float z=(1-e*e)*fminf(1.f,cos*4.f)/(1.f+.05f*rr);
        if(z>best){index=k;best=z;}
    }
    auto color=src(g,ref,x,y);
    int slot=bin(color.x,color.y,color.z);
    float w=256.f*fminf(m.strength,1.f)*(__popc(m.mask)>1?1.f:.6f);
    #pragma unroll
    for(int b=0;b<2;b++){
        if(b && index<0)continue;
        int k=b?index:s.models;
        unsigned n=__float2uint_rn(b?w*best:w);
        if(n){
            auto& cell=bins[k*cells+slot];
            atomicAdd(&cell.weight,(unsigned long long)n);
            atomicOr(&cell.cameras,signature(ref));
            // Distribute the population counter to avoid a hot address on
            // the scene histogram. The reduction follows the accumulation.
            atomicAdd(totals+256*k+(i&255),(unsigned long long)n);
        }
    }
}
__global__ void sumCounts(const unsigned long long* split,float* totals){
    __shared__ unsigned long long work[256];
    int t=threadIdx.x;
    work[t]=split[blockIdx.x*256+t];
    for(int step=128;step;step/=2){
        __syncthreads();
        if(t<step)work[t]+=work[t+step];
    }
    if(!t)totals[blockIdx.x]=float(work[0])*(1.f/256.f);
}
__global__ void unpack(const Bin* input,Cell* data){
    int id=blockIdx.x*blockDim.x+threadIdx.x;
    data[id]={input[id].cameras,float(input[id].weight)*(1.f/256.f)};
}
__global__ void blur(const Cell* in,Cell* out,int stride){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    out[i]=smooth(in,i,stride);
}
__global__ void odds(const Cell* counts,const float* populations,float* values,int planes,float prior){
    int i=blockIdx.x*blockDim.x+threadIdx.x,k=i/cells;
    auto c=counts[i];
    values[i]=support(c.mass,populations[k],counts[planes*cells+i%cells].mass,populations[planes],distinct(c.cameras),prior);
}
struct Storage {
    Buffer<float> probability;
    void build(Geometry g,const Measure* ties,const Surface* planes,PlanarColor src,Settings s){
        int n=s.models+1,size=n*cells;
        Buffer<Bin> hist(size);hist.fill();
        Buffer<unsigned long long> split(n*256);split.fill();
        Buffer<float> populations(n);
        Buffer<Cell> data(size),tmp(size);
        probability.reset(s.models*cells);
        accumulate<<<dim3(up(up(g.w,3)*up(g.h,3),128),1,g.m),128>>>(g,ties,planes,src,s,hist.get(),split.get());
        sumCounts<<<n,256>>>(split.get(),populations.get());
        unpack<<<size/128,128>>>(hist.get(),data.get());
        for(int stride:{1,side,side*side}){
            blur<<<size/128,128>>>(data.get(),tmp.get(),stride);
            std::swap(data,tmp);
        }
        odds<<<s.models*cells/128,128>>>(data.get(),populations.get(),probability.get(),s.models,s.colorPrior);
        CUDA(cudaGetLastError());
    }
    Model view()const{return {probability.get()};}
};
}
