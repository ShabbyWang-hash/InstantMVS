#pragma once
#include "peak.h"
// An interval certificate for the public 61-sample disparity test. Only
// strict interior minima may disqualify a ray before the outside shell is
// evaluated. A missing neighbor is never assumed to have high cost.
namespace idpe::cascade {
constexpr unsigned full=0xffffffffu;
// Two camera ranks per warp. The lower half and the upper half take
// successive positive-weight sources. Add both terms in the original order.
__device__ __forceinline__ ProbeCost pair(const ProbeRef& ref,int2 p,float4 normal,float z,
        unsigned selected,const uchar* weights,float sum,DataPassHelper* h,bool in){
    int lane=threadIdx.x;
    const auto& cam=h->cameras_cuda[0];
    normal.w=GetDistance2Origin(cam,p,z,normal);
    auto pi=effectivePlane(normal,cam);
    float peak=0,local=0;
    #pragma unroll 1
    while(selected){
        int left=__ffs(selected);
        selected&=selected-1;
        int right=__ffs(selected);
        selected&=selected-1;
        int j=lane<16?left:right;
        float w=j?weights[j-1]:0,photo=0,geom=0;
        if(w && in){
            photo=probeNCC(ref,p,pi,j,h);
            if(h->params->geom_consistency)geom=h->params->geom_factor*ComputeGeomConsistencyCost(p,j,normal,h);
        }
        #pragma unroll
        for(int k=0;k<2;k++){
            int from=(lane&15)+16*k;
            float x=__shfl_sync(full,photo,from);
            float y=__shfl_sync(full,geom,from);
            float f=__shfl_sync(full,w,from);
            peak+=(x+y)*f;
            local+=x*f;local+=y*f;
        }
    }
    return in?ProbeCost{peak/sum,local/sum}:ProbeCost{2,2};
}
template<bool Pair>
__device__ __forceinline__ ProbeCost evaluate(ProbeRef& cache,int2 p,float4 normal,float fb,float disp,int offset,
        bool current,unsigned selected,const uchar* weights,float sum,DataPassHelper* h,float& z){
    z=current?normal.w:fb/(disp+offset);
    bool in=current || (z>=h->params->depth_min && z<=h->params->depth_max);
    if constexpr(Pair)return pair(cache,p,normal,z,selected,weights,sum,h,in);
    else return in?evaluateProbe(cache,p,normal,z,selected,weights,sum,h):ProbeCost{2,2};
}
template<int Mode,int Warps=4>
__global__ void probe(DataPassHelper* h){
    constexpr int reach=Mode==1?15:7;
    __shared__ ProbeRef caches[Warps];
    int i=blockIdx.x*Warps+threadIdx.y;
    int lane=threadIdx.x,w=h->width,hh=h->height;
    if(i>=w*hh)return;
    auto& ref=caches[threadIdx.y];
    int2 p=make_int2(i%w,i/w);
    bool margin=p.x<6||p.y<6||p.x>=w-6||p.y>=hh-6;
    const auto& c=h->cameras_cuda[0];
    unsigned selected=h->selected_views_cuda[i]&((1u<<(h->params->num_images-1))-1);
    float4 normal=TransformNormal2RefCam(c,h->plane_hypotheses_cuda[i]);
    if(!selected || !normal.w){
        if(!lane)h->weak_info_cuda[i]=UNKNOWN;
        return;
    }
    auto weights=h->view_weight_cuda+MAX_IMAGES*i;
    float base=0,sum=0;
    if(!lane)for(unsigned m=selected;m;m&=m-1){
        int j=__ffs(m);
        const auto& b=h->cameras_cuda[j];
        float x=c.c[0]-b.c[0],y=c.c[1]-b.c[1],z=c.c[2]-b.c[2];
        base+=sqrtf(x*x+y*y+z*z);
        sum+=weights[j-1];
    }
    sum=__shfl_sync(full,sum,0);
    if(!sum){if(!lane)h->weak_info_cuda[i]=margin?UNKNOWN:WEAK;return;}
    base=__shfl_sync(full,base,0)/__popc(selected);
    float fb=chart_sampling::focal(c.K[0])*base,disp=fb/normal.w;
    prepareRef<32>(ref,p,lane,full);
    int offset=(lane&(reach*2+1))-reach;
    bool current=offset==reach+1;
    float z;
    auto a=evaluate<(Mode!=1)>(ref,p,normal,fb,disp,offset,current,selected,weights,sum,h,z);
    if(lane<2*reach+1)ref.costs[30+offset]=fminf(2.f,a.peak);
    float now=__shfl_sync(full,a.peak,reach*2+1);
    float local=abs(offset)<=5?a.local:2.f;
    int winner=lane;
    minIndex<32>(local,winner,full);
    float bestZ=__shfl_sync(full,z,winner);
    if(!lane && local<2.f && now-local>.1)h->plane_hypotheses_cuda[i].w=bestZ;
    if(margin){if(!lane)h->weak_info_cuda[i]=UNKNOWN;return;}
    __syncwarp();
    int j=31-reach+lane;
    bool interior=lane<2*reach-1;
    float cost=interior && peaks::low(ref.costs,j)?ref.costs[j]:2.f;
    minIndex<32>(cost,j,full);
    int index=__shfl_sync(full,j,0);
    float low=__shfl_sync(full,cost,0);
    if(!peaks::viable(low,index,h->params->weak_peak_radius)){
        if(!lane)h->weak_info_cuda[i]=WEAK;
        return;
    }
    if constexpr(Mode!=1){
        // -23..-8, +8..+23. Strict minima at +/-7 now have both neighbors.
        int far=lane<16?lane-23:lane-8;
        float v=evaluate<false>(ref,p,normal,fb,disp,far,false,selected,weights,sum,h,z).peak;
        ref.costs[30+far]=fminf(2.f,v);
        __syncwarp();
        int k=lane<16?8+lane:21+lane;
        if(__any_sync(full,peaks::displaces(ref.costs,k,low))){
            if(!lane)h->weak_info_cuda[i]=WEAK;
            return;
        }
    }
    constexpr int remaining=Mode==1?14:6;
    int t=Mode==2?lane&15:lane;
    int far=t<remaining?t-29:t-remaining+30-remaining;
    if constexpr(Mode==2){
        auto v=evaluate<true>(ref,p,normal,fb,disp,t<2*remaining?far:0,false,selected,weights,sum,h,z);
        if(lane<2*remaining)ref.costs[30+far]=fminf(2.f,v.peak);
    }else if(lane<2*remaining){
        auto v=evaluate<false>(ref,p,normal,fb,disp,far,false,selected,weights,sum,h,z);
        ref.costs[30+far]=fminf(2.f,v.peak);
    }
    __syncwarp();
    if(!lane)h->weak_info_cuda[i]=peaks::decide(ref.costs,low,index)?STRONG:WEAK;
}
inline void launch(DataPassHelper* info,int n,int mode,bool half=false){
    dim3 b(32,4);int blocks=(n+3)/4;
    if(mode==1)probe<1><<<blocks,b>>>(info);
    else if(mode==2)probe<2><<<blocks,b>>>(info);
    else if(mode==3)probe<3><<<blocks,b>>>(info);
    else if(mode==4)probeAndRefine<8,16,1><<<(n+7)/8,dim3(16,8)>>>(info);
    else if(mode==5)probeAndRefine<8,16,2><<<(n+7)/8,dim3(16,8)>>>(info);
    else if(mode==6)probeAndRefine<8,16,3><<<(n+7)/8,dim3(16,8)>>>(info);
    else if(mode==7)probeAndRefine<4,32,2><<<blocks,b>>>(info);
    else if(mode==8)probeAndRefine<8,16,-2><<<(n+7)/8,dim3(16,8)>>>(info);
    else if(half)probeAndRefine<8,16><<<(n+7)/8,dim3(16,8)>>>(info);
    else probeAndRefine<4><<<blocks,b>>>(info);
}
}
