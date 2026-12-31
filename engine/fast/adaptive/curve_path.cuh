// Local disparity windows have independent centers, spacings and slopes.
// Transport each candidate into the preceding window before applying the
// path penalty. Labels outside that window must pay the discontinuity cost.
#pragma once
#include "model.cuh"
namespace idpe::adaptive::curve {
constexpr int extent=16,zero=7;
constexpr unsigned all=0xffffffffu;
struct alignas(16) Chart {
    float center,step,dx,dy;
    AD float depth(int index)const{return center+step*(index-zero);}
    AD float index(float rho)const{return (rho-center)/step+zero;}
    AD float slope(int axis)const{return axis?dy:dx;}
};
AD int low3(int mid,int left,int right,int penalty){
    int b=left<right?left:right;
    return mid<b+penalty?mid:b+penalty;
}
GD int shiftMin(unsigned mask,int value){
    return __reduce_min_sync(mask,value);
}
GD int costAt(unsigned mask,int prev,int offset,int bad){
    int value=__shfl_sync(mask,prev,max(0,min(extent-1,offset)),extent);
    return unsigned(offset)<extent?value:bad;
}
GD int relation(unsigned mask,int prev,int best,int target,int p1,int p2){
    int stop=best+p2;
    int core=costAt(mask,prev,target,stop);
    int left=costAt(mask,prev,target-1,stop),right=costAt(mask,prev,target+1,stop);
    return min(stop,low3(core,left,right,p1))-best;
}
__global__ void line(Geometry g,const Chart* model,const uchar* input,unsigned short* sums,
                     int axis,int dir,float power,bool tilt){
    int t=int(threadIdx.x);
    int k=t%extent;
    unsigned mask=65535u<<((t/extent)*extent);
    int id=(int(blockIdx.x)*blockDim.y+int(threadIdx.y))*2+t/extent;
    int many=axis?g.w:g.h,limit=axis?g.h:g.w;
    int ref=id/many,fixed=id%many;
    if(ref>=g.m)return;
    int prev=0,best=0;
    Chart before{0,1,0,0};
    float y0=0;
    int small=max(1,__float2int_rn(5.f*power));
    #pragma unroll 1
    for(int iter=0;iter<limit;iter++){
        int i=dir==1?iter:limit-1-iter;
        int x=axis?fixed:i,y=axis?i:fixed;
        int p=g.at(ref,x,y);
        auto now=model[p];
        size_t addr=size_t(p)*extent+k;
        int data=input[addr],sum=sums[addr];
        float luma=g.gray(ref,x,y);
        int jump=small+__float2int_rn(48.f*power/(1.f+.065f*fabsf(luma-y0)));
        float correction=tilt?.5f*dir*(before.slope(axis)+now.slope(axis)):0;
        int key=__float2int_rn(clampf(before.index(now.depth(k)-correction),-4.f,20.f));
        int extra=relation(mask,prev,best,key,small,jump);
        prev=data+(iter?extra:0);
        sums[addr]=sum+prev;
        best=shiftMin(mask,prev);
        before=now;y0=luma;
    }
}
inline void aggregate(Geometry g,const Chart* chart,const uchar* volume,unsigned short* sums,float power,bool tilt){
    for(int axis=0;axis<2;axis++)for(int dir:{-1,1}){
        int n=g.m*(axis?g.w:g.h);
        line<<<up(n,8),dim3(32,4)>>>(g,chart,volume,sums,axis,dir,power,tilt);
    }
    CUDA(cudaGetLastError());
}
}
