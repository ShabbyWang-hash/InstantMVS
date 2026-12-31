// The fine rotations have shift_range == 1. Their sampling paths are
// deterministic once the point's edge gate is known. March neighboring
// pixels in the same direction, then transpose before RANSAC.
#pragma once
#include "warp_support.cuh"
namespace idpe::panel {
__global__ void prepare(const DataPassHelper* d,short2* nearest){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<d->width*d->height && d->weak_info_cuda[i]==STRONG)
        nearest[i]=make_short2(i%d->width,i/d->width);
}
struct Lookup {
    const DataPassHelper* h;
    const short2* samples;
    int w,hh;
    __device__ __forceinline__ short2 operator()(int x,int y)const{
        return x<6 || y<6 || x>=w-6 || y>=hh-6?make_short2(-1,-1):samples[x+y*w];
    }
};
__device__ __forceinline__ bool gate(const DataPassHelper* d,int i) {
    // Read only. The RANSAC kernel still advances the stored stream by
    // exactly one draw and writes the new complexity.
    auto rng=d->rand_states_cuda[i];
    return curand_uniform(&rng)-FLT_EPSILON>=d->complex_cuda[i];
}
__global__ void rays(DataPassHelper* d,fence::Map map,short2* out,int start,int n) {
    __shared__ short2 tile[8][33];
    int lane=threadIdx.x,warp=threadIdx.y;
    int pixel=blockIdx.x*32+lane,dir=blockIdx.y*8+warp;
    int i=start+pixel;
    short2 a=make_short2(-1,-1);
    if(pixel<n && d->weak_info_cuda[i]==WEAK){
        Lookup lookup{d,d->weak_nearest_strong,d->width,d->height};
        int2 p=make_int2(i%d->width,i/d->width);
        curandState unused{};
        a=trace<4,true>(lookup,p,dir,gate(d,i),unused,map,map.get(p,d));
    }
    tile[warp][lane]=a;
    __syncthreads();
    int u=warp*4+lane/8,v=lane%8;
    int j=blockIdx.x*32+u;
    if(j<n)out[j*32+blockIdx.y*8+v]=tile[v][u];
}
__global__ void verify(const DataPassHelper* d,fence::Map map,const short2* list,
                       int start,int n,unsigned* count){
    int idx=blockIdx.x*blockDim.y+threadIdx.y;
    if(idx>=n)return;
    int i=start+idx;
    if(d->weak_info_cuda[i]!=WEAK)return;
    int lane=threadIdx.x;
    int2 p=make_int2(i%d->width,i/d->width);
    NearestLookup read{d,d->width,d->height};
    auto a=list[idx*32+lane];
    curandState unused{};
    bool bounded=gate(d,i);
    auto b=trace<4,true>(read,p,lane,bounded,unused,map,map.get(p,d));
    unsigned mask=__ballot_sync(~0u,a.x!=b.x || a.y!=b.y);
    unsigned ok=__ballot_sync(~0u,a.x>=0);
    if(!lane){
        if(mask)atomicAdd(count,__popc(mask));
        atomicAdd(count+1,32u);
        atomicAdd(count+2,__popc(ok));
        if(bounded)atomicAdd(count+3,32u);
    }
}
inline void generate(const DataPassHelper& d,DataPassHelper* device,fence::Map map,
                     short2* records,bool check) {
    int n=d.width*d.height;
    prepare<<<(n+255)/256,256>>>(device,d.weak_nearest_strong);
    // At this point weights are dead. Reuse the 32 byte per-pixel weight
    // allocation for up to a quarter of the 32 rays per pixel at a time.
    int stride=n/4;
    Buffer<unsigned> count(check?4:0);
    if(check)count.fill();
    for(int start=0;start<n;start+=stride){
        int m=std::min(n-start,stride);
        rays<<<dim3((m+31)/32,4),dim3(32,8)>>>(device,map,records,start,m);
        if(check)verify<<<(m+3)/4,dim3(32,4)>>>(device,map,records,start,m,count.get());
        groupNeighbours<4,true,4,true><<<(m+3)/4,dim3(32,4)>>>(device,map,records,start,m);
    }
    if(check){
        unsigned h[4];count.read(h);
        std::cout<<"panel rays "<<h[1]<<" valid "<<h[2]<<" bounded "<<h[3]<<" mismatch "<<h[0]<<std::endl;
        if(h[0])throw std::runtime_error("same-direction trace disagrees with pixel trace");
    }
}
}
