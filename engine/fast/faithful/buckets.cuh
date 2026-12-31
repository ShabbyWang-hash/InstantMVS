// After neighborhood fitting the nearest-strong and reliability maps have
// no readers for the rest of the visit. Use their storage to compact the
// active rays and group similar patch sizes. Preserve both parity barriers.
#pragma once
namespace idpe {
__device__ unsigned bucketSize[32],bucketNext[32],bucketPopulation;
template<bool Weak>
__device__ __forceinline__ int position(int z,int width,int parity){
    int x=z%width,y=z/width;
    if constexpr(!Weak)y=2*y+((x&1)^parity);
    return y*width+x;
}
__device__ __forceinline__ int workGroup(DataPassHelper* h,int idx){
    int size=0;
    #pragma unroll
    for(int j=1;j<=8;j++)size+=h->neighbours_cuda[idx*9+j].x>=0;
    float4 fit=h->fit_plane_hypotheses_cuda[idx];
    if(fit.x==0 && fit.y==0 && fit.z==0)return size;
    return size+9+9*(h->radius_cuda[idx]==0);
}
template<bool Weak>
__global__ void groupCount(DataPassHelper* h,int n,int parity){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    int idx=position<Weak>(i,h->width,parity);
    if(idx>=h->width*h->height)return;
    bool on=(h->weak_info_cuda[idx]==WEAK)==Weak;
    auto* labels=h->weak_reliable_cuda;
    if(!on){labels[idx]=255;return;}
    int kind=Weak?workGroup(h,idx):0;
    labels[idx]=uchar(kind);
    unsigned mask=__match_any_sync(__activemask(),kind);
    if(int(threadIdx.x&31)==__ffs(mask)-1)atomicAdd(&bucketSize[kind],__popc(mask));
}
__global__ void groupBegin(){
    int lane=threadIdx.x;
    unsigned v=bucketSize[lane],a=v;
    #pragma unroll
    for(int d=1;d<32;d*=2){
        unsigned prior=__shfl_up_sync(~0u,a,d);
        if(lane>=d)a+=prior;
    }
    bucketNext[lane]=a-v;
    if(lane==31)bucketPopulation=a;
}
template<bool Weak>
__global__ void groupScatter(DataPassHelper* h,int n,int parity){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    int idx=position<Weak>(i,h->width,parity);
    if(idx>=h->width*h->height)return;
    int kind=h->weak_reliable_cuda[idx];
    if(kind==255)return;
    unsigned active=__match_any_sync(__activemask(),kind);
    unsigned lane=threadIdx.x&31,first=__ffs(active)-1;
    unsigned base=0;
    if(lane==first)base=atomicAdd(&bucketNext[kind],__popc(active));
    base=__shfl_sync(active,base,first);
    auto* ids=reinterpret_cast<int*>(h->weak_nearest_strong);
    ids[base+__popc(active&((1u<<lane)-1))]=idx;
}
template<bool Weak>
inline void groupRays(int n,int parity,DataPassHelper* h){
    void* sizes;
    CUDA(cudaGetSymbolAddress(&sizes,bucketSize));
    CUDA(cudaMemsetAsync(sizes,0,32*sizeof(unsigned)));
    groupCount<Weak><<<(n+255)/256,256>>>(h,n,parity);
    groupBegin<<<1,32>>>();
    groupScatter<Weak><<<(n+255)/256,256>>>(h,n,parity);
}
}
