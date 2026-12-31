// Mode of the same finite-support quadratic that scores one scene plane.
// Each block holds a fixed normal and solves for its offset over a random
// subset of the current stereo ties. It exports a proposal, never an inlier
// assignment. Every proposal will be rescored on the common full test set.
#pragma once
#include "parallel_mode.h"
#include "axial.h"
#include "tangent.cuh"
#include <cub/block/block_radix_sort.cuh>
#include <cub/block/block_scan.cuh>
#include <cub/block/block_reduce.cuh>
namespace idpe::adaptive::offset {
constexpr int threads=128,items=4,samples=threads*items/2;
using Sort=cub::BlockRadixSort<double,threads,items,int>;
using Scan=cub::BlockScan<Polynomial,threads>;
using Reduce=cub::BlockReduce<Best,threads>;
struct First {
    GD Best operator()(Best a,Best b)const{a.offer(b);return a;}
};
struct Entry {double at,width,mass;};
struct Data {
    union {
        Sort::TempStorage sort;
        Scan::TempStorage scan;
        Reduce::TempStorage reduce;
    };
    double first[threads+1];
    Entry tie[samples];
    double winner;
};
template<bool OpenOnly=false> GD Best solve(Data& d){
    int lane=threadIdx.x;
    double key[items];
    int index[items];
    #pragma unroll
    for(int k=0;k<items;k++){
        int i=items*lane+k;
        Entry a=d.tie[i/2];
        key[k]=a.at+((k&1)?a.width:-a.width);
        index[k]=i;
    }
    Sort(d.sort).Sort(key,index);
    __syncthreads();
    d.first[lane]=key[0];
    if(lane==threads-1)d.first[threads]=key[items-1];
    Polynomial q[items];
    #pragma unroll
    for(int k=0;k<items;k++){
        Entry a=d.tie[index[k]/2];
        q[k]=Polynomial::change(a.at,a.width,a.mass,!(index[k]&1));
    }
    Scan(d.scan).InclusiveSum(q,q);
    __syncthreads();
    Best best{};
    #pragma unroll
    for(int k=0;k<items;k++){
        double right=k==items-1?d.first[lane+1]:key[k+1];
        if constexpr(OpenOnly)best.offer(q[k].stationary(key[k],right));
        else best.offer(q[k].maximum(key[k],right));
    }
    auto result=Reduce(d.reduce).Reduce(best,First{});
    __syncthreads();
    return result; // Thread zero holds the winning stationary point.
}
GD int wrap(int i,int n){return i>=n?i-n:i;}
GD double project(float3 n,float3 p){return double(n.x)*p.x+double(n.y)*p.y+double(n.z)*p.z;}
__global__ void propose(const Hit* pool,Surface* out,Settings s,int iter){
    __shared__ Data d;
    int id=blockIdx.x;
    int lane=threadIdx.x;
    Random rng(mix32(s.seed^unsigned(id)^0x71d34689u)+iter*19467u);
    auto a=s.orientationTable[rng.index(axial::count)];
    if(!(rng.value()<a.w)){
        if(!lane)out[id]={};
        return;
    }
    auto n=normal(a);
    int first=rng.index(s.poolSize);
    double origin=project(n,normal(pool[first].position));
    #pragma unroll
    for(int j=0;j<samples;j+=threads){
        int k=j+lane;
        auto h=pool[wrap(first+k,s.poolSize)];
        double mass=h.viewing.w*clampf(dot3(n,normal(h.viewing))*5.f,0.f,1.f);
        if(mass>0 && h.position.w>0){
            double center=project(n,normal(h.position))-origin;
            double width=double(s.distance)/h.position.w;
            d.tie[k]={center,width,mass};
        }else d.tie[k]={0,0,0};
    }
    __syncthreads();
    auto solution=s.modeOpen?solve<true>(d):solve<false>(d);
    if(!lane)d.winner=solution.position;
    __syncthreads();
    Best nearest{};
    #pragma unroll
    for(int j=0;j<samples;j+=threads){
        int k=j+lane;
        Entry e=d.tie[k];
        if(!(e.mass>0))continue;
        double x=(d.winner-e.at)/e.width;
        nearest.offer({double(k),e.mass*(1-x*x)});
    }
    auto center=Reduce(d.reduce).Reduce(nearest,First{});
    if(!lane){
        Surface p{};
        if(solution.value>0 && center.value>0){
            float3 x=normal(pool[wrap(first+int(center.position),s.poolSize)].position);
            float b=float(origin+solution.position);
            p.form=coeff(n,b);
            p.center=coeff(madd(n,b-dot3(n,x),x),1);
        }
        out[id]=p;
    }
}
}
