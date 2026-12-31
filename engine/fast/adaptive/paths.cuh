// Four directions of semi-global aggregation on a quantized matching volume.
// Each warp holds a path, each lane a contiguous group of disparities.
#pragma once
#include "model.cuh"
namespace idpe::adaptive::paths {
constexpr unsigned full=0xffffffffu;
template<int N> struct alignas(N) Scores {uchar v[N];};
template<int N> struct alignas((2*N>16?16:2*N)) Costs {unsigned short v[N];};
GD int travel(int value,int p,int m){
    return min(value,m+p);
}
template<int D>
__global__ void paths(Geometry g,const Scores<D/32>* __restrict__ src,Costs<D/32>* __restrict__ dst,
                      int axis,int dir,float penalty) {
    constexpr int N=D/32;
    int pid=blockIdx.x*blockDim.y+threadIdx.y;
    int n=axis?g.h:g.w,number=axis?g.w:g.h;
    int k=pid/number,b=pid%number;
    if(k>=g.m)return;
    int lane=threadIdx.x;
    int line[N]={};
    float before=0;
    int best=0;
    int p1=max(1,__float2int_rn(5.f*penalty));
    #pragma unroll 1
    for(int i=0;i<n;i++){
        int step=dir>0?i:n-1-i;
        int x=axis?b:step,y=axis?step:b;
        size_t id=32ull*g.at(k,x,y)+lane;
        auto patch=src[id];
        auto result=dst[id];
        float color=g.gray(k,x,y);
        int p2=p1+__float2int_rn(40.f*penalty/(1.f+.065f*fabsf(color-before)));
        before=color;
        int left=__shfl_up_sync(full,line[N-1],1);
        int right=__shfl_down_sync(full,line[0],1);
        if(!lane)left=65535;
        if(lane==31)right=65535;
        int low=INT_MAX;
        // The self value already dominates a padded endpoint. Updating left
        // in registers preserves the previous pixel while overwriting line.
        #pragma unroll
        for(int j=0;j<N;j++){
            int old=line[j];
            int r=j+1<N?line[j+1]:right;
            int carry=min(best+p2,travel(old,p1,min(left,r)))-best;
            int next=patch.v[j]+carry;
            line[j]=next;left=old;
            low=min(low,next);
            result.v[j]+=next;
        }
        best=__reduce_min_sync(full,low);
        dst[id]=result;
    }
}
template<int D> inline void aggregate(Geometry g,const uchar* bytes,unsigned short* sums,float factor){
    auto input=reinterpret_cast<const Scores<D/32>*>(bytes);
    auto out=reinterpret_cast<Costs<D/32>*>(sums);
    for(int axis=0;axis<2;axis++)for(int dir:{-1,1}){
        int rows=(axis?g.w:g.h)*g.m;
        paths<D><<<up(rows,4),dim3(32,4)>>>(g,input,out,axis,dir,factor);
    }
    CUDA(cudaGetLastError());
}
}
