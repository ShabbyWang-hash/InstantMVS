#pragma once
#include "tangent.cuh"
#include "region_height.h"
#include <cub/device/device_radix_sort.cuh>
namespace idpe::adaptive::height {
struct Source {
    Geometry g;
    const Surface* surfaces;
    const uchar* groups;
    Field local,model;
    Plan plan;
    GD Ray ray(int id)const{return {g,id%g.w,(id/g.w)%g.h,id/g.n()};}
    GD Word key(Ray r,int k,float rho,float& d)const{
        Surface m=surfaces[k];
        auto n=normal(m.form);
        d=-m.dist(r.lens().center);
        // The first camera defines the gauge used by all other views.
        auto X=r.lens().point(r.x,r.y,rho);
        int axis=fabsf(n.x)<=fabsf(n.y)?0:1;
        if(fabsf(n.z)<fminf(fabsf(n.x),fabsf(n.y)))axis=2;
        auto u=unit(cross3(n,upAxis(axis)));
        auto v=cross3(n,u);
        return tile(k,__float2int_rd(dot3(u,X)*plan.bins),__float2int_rd(dot3(v,X)*plan.bins));
    }
};
enum Stats{observed,distinct,covered,available,moved,opened,rejected,total};
__global__ static void collect(Source src,int w,int h,int n,Word* out){
    int j=blockIdx.x*blockDim.x+threadIdx.x;
    if(j>=n)return;
    int step=src.plan.step;
    int ref=j/(w*h),x=(j%w)*step+ref%step,y=(j/w%h)*step+ref/step%step;
    out[j]=empty;
    if(!src.g.in(x,y))return;
    Ray r{src.g,x,y,ref};int id=r.id();
    int k=src.groups[id]-1;
    if(k<0 || src.model.quality[id]!=124)return;
    float rho=src.model.plane[id].x,local=src.local.plane[id].x,d;
    if(!(rho>0 && local>0))return;
    Word key=src.key(r,k,rho,d);
    float delta=d*(rho/local-1);
    out[j]=record(key,delta);
}
__global__ static void population(const Word* a,int count,int* stats){
    int j=blockIdx.x*blockDim.x+threadIdx.x;
    if(j>=count || a[j]==empty)return;
    if(j==count-1 || a[j+1]==empty)stats[observed]=j+1;
    if(j==0 || (a[j-1]>>16)!=(a[j]>>16))atomicAdd(&stats[distinct],1);
}
__global__ static void readout(Source src,const Word* sorted,int n,int* stats){
    int id=blockIdx.x*blockDim.x+threadIdx.x;
    bool active=id<src.g.size() && src.groups[id]>0 && src.model.quality[id]==124;
    unsigned live=__ballot_sync(0xffffffffu,active);
    if(!active)return;
    Ray r=src.ray(id);int k=src.groups[id]-1;
    float4 p=src.model.plane[id];
    float d=0;
    auto group=src.key(r,k,p.x,d);
    unsigned peers=__match_any_sync(live,group);
    int first=__ffs(peers)-1;
    Quantile q{0,-1};
    if((threadIdx.x&31)==first)q=lookup(sorted,n,group);
    q.middle=__shfl_sync(peers,q.middle,first);
    q.span=__shfl_sync(peers,q.span,first);
    bool changed=false,open=false,invalid=false;
    if(q.seen()){
        float h=q.value();
        if((src.plan.mode&1) && h!=0){
            float a=d/(d+h);
            float4 update=make_float4(p.x*a,p.y*a,p.z*a,p.w);
            if(a>0 && legal(r,update)){src.model.plane[id]=update;changed=true;}
            else invalid=true;
        }
        if((src.plan.mode&2) && q.unresolved(d,src.plan.tolerance)){
            // Both labels are weak for fusion. The second permits later searches.
            src.model.quality[id]=117;
            open=true;
        }
    }
    if(stats){
        unsigned seen=__ballot_sync(live,q.seen());
        unsigned updates=__ballot_sync(live,changed);
        unsigned allowed=__ballot_sync(live,open);
        unsigned skipped=__ballot_sync(live,invalid);
        if((threadIdx.x&31)==unsigned(__ffs(live)-1)){
            atomicAdd(&stats[available],__popc(live));atomicAdd(&stats[covered],__popc(seen));
            atomicAdd(&stats[moved],__popc(updates));atomicAdd(&stats[opened],__popc(allowed));
            atomicAdd(&stats[rejected],__popc(skipped));
        }
    }
}
inline void solve(Source src,Runtime& time){
    int w=up(src.g.w,src.plan.step),h=up(src.g.h,src.plan.step),n=w*h*src.g.m;
    Buffer<int> stats(time.profile?total:0);
    if(stats.size())stats.fill();
    Buffer<Word> input(n),output(n);
    size_t bytes=0;
    CUDA(cub::DeviceRadixSort::SortKeys(nullptr,bytes,input.get(),output.get(),n));
    Buffer<uchar> scratch(bytes);
    collect<<<up(n,128),128>>>(src,w,h,n,input.get());
    CUDA(cudaGetLastError());
    CUDA(cub::DeviceRadixSort::SortKeys(scratch.get(),bytes,input.get(),output.get(),n));
    time.mark("height_group",src.g.step);
    if(stats.size())population<<<up(n,128),128>>>(output.get(),n,stats.get());
    CUDA(cudaGetLastError());
    readout<<<up(src.g.size(),128),128>>>(src,output.get(),n,stats.get());
    time.mark("height_read",src.g.step);
    if(stats.size()){
        int v[total];stats.read(v);
        std::cout<<"region samples "<<v[observed]<<" groups "<<v[distinct]<<" covered "<<v[covered]
                 <<" assigned "<<v[available]<<" moved "<<v[moved]<<" released "<<v[opened]
                 <<" skipped "<<v[rejected]<<std::endl;
    }
}
}
