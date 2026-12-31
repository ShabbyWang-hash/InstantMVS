// The fine rotations have shift_range == 1. Their sampling paths are
// deterministic once the point's edge gate is known. March neighboring
// pixels in the same direction, then transpose before RANSAC.
#pragma once
#include "warp_support.cuh"
#include "ray_team.h"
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
struct FieldRay {
    int2 p;
    short2 origin;
    bool bounded;
};
struct March {
    Lookup lookup;
    fence::Map map;
    float2 d,t;
    __device__ __forceinline__ bool tryRadius(FieldRay ray,int r,short2& hit)const{
        hit=make_short2(-1,-1);
        if(r>MAX_SEARCH_RADIUS)return true;
        auto p=ray.p;
        float x=p.x+d.x*r,y=p.y+d.y*r;
        if(x<0 || y<0 || x>=lookup.w || y>=lookup.hh)return true;
        short2 q=lookup(int(p.x+t.x*r),int(p.y+t.y*r));
        if(q.x<0)return false;
        float2 delta=make_float2(q.x-p.x,q.y-p.y);
        NormalizeVec2(&delta);
        constexpr float angle=45.f/4;
        const float limit=cos((angle/2.f)*M_PI/180.f);
        if(!(Vec2DotVec2(delta,d)>limit))return false;
        if(ray.bounded && map.hit(ray.origin,map.get(q,lookup.h)))return false;
        hit=q;
        return true;
    }
};
// Every lane participates in the shuffle and ballot operations, including
// trailing pixels outside the image, inactive rays, and unused group slots.
__device__ __forceinline__ short2 share(const March& test,FieldRay ray,bool live,int threshold){
    constexpr unsigned all=0xffffffffu;
    int lane=threadIdx.x;
    short2 result=make_short2(-1,-1);
    int start=2;
    unsigned todo;
    do{
        #pragma unroll 1
        for(int k=0;k<8;k++){
            if(live && test.tryRadius(ray,start,result))live=false;
            start=next(start);
        }
        todo=__ballot_sync(all,live);
    }while(__popc(todo)>threshold);
    if(!todo)return result;
    int count=__popc(todo),width=32/count;
    int rank=lane/width;
    int member=__ffs(nth(todo,rank))-1;
    int owner=member<0?0:member;
    FieldRay mine{};
    mine.p.x=__shfl_sync(all,ray.p.x,owner);mine.p.y=__shfl_sync(all,ray.p.y,owner);
    mine.origin.x=__shfl_sync(all,int(ray.origin.x),owner);
    mine.origin.y=__shfl_sync(all,int(ray.origin.y),owner);
    mine.bounded=__shfl_sync(all,int(ray.bounded),owner)!=0;
    int first=__popc(todo&lower(lane))*width;
    unsigned group=live?interval(first,width):0u;
    // After the first 8 samples every next radius increments by exactly 25.
    int r=start+25*(lane-rank*width);
    #pragma unroll 1
    while(todo){
        bool work=member>=0 && (todo&(1u<<owner));
        short2 sample=make_short2(-1,-1);
        bool ready=work && test.tryRadius(mine,r,sample);
        unsigned stops=__ballot_sync(all,ready);
        // Each owner retains its original lane in the horizontal panel.
        // The lowest group bit is the earliest success or boundary.
        int winner=__ffs(group&stops)-1;
        short2 value=make_short2(__shfl_sync(all,int(sample.x),max(winner,0)),
                                 __shfl_sync(all,int(sample.y),max(winner,0)));
        if(live && winner>=0){result=value;live=false;}
        todo=__ballot_sync(all,live);
        r+=25*width;
    }
    return result;
}
template<bool Team>
__global__ void rays(DataPassHelper* d,fence::Map map,short2* out,int start,int n,int threshold) {
    __shared__ short2 tile[8][33];
    int lane=threadIdx.x,warp=threadIdx.y;
    int pixel=blockIdx.x*32+lane,dir=blockIdx.y*8+warp;
    int i=start+pixel;
    short2 a=make_short2(-1,-1);
    bool live=pixel<n && d->weak_info_cuda[i]==WEAK;
    Lookup lookup{d,d->weak_nearest_strong,d->width,d->height};
    int2 p=make_int2(i%d->width,i/d->width);
    if constexpr(Team){
        FieldRay ray{p,live?map.get(p,d):make_short2(-1,-1),live && gate(d,i)};
        float2 axis=traceDirection<4>(dir),t=make_float2(axis.x*20,axis.y*20);
        NormalizeVec2(&t);
        a=share({lookup,map,axis,t},ray,live,threshold);
    }else if(live){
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
                     short2* records,bool check,int threshold) {
    int n=d.width*d.height;
    prepare<<<(n+255)/256,256>>>(device,d.weak_nearest_strong);
    // At this point weights are dead. Reuse the 32 byte per-pixel weight
    // allocation for up to a quarter of the 32 rays per pixel at a time.
    int stride=n/4;
    Buffer<unsigned> count(check?4:0);
    if(check)count.fill();
    for(int start=0;start<n;start+=stride){
        int m=std::min(n-start,stride);
        if(threshold)rays<true><<<dim3((m+31)/32,4),dim3(32,8)>>>(device,map,records,start,m,threshold);
        else rays<false><<<dim3((m+31)/32,4),dim3(32,8)>>>(device,map,records,start,m,0);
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
