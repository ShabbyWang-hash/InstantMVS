// Test the local DPE plane against the proposed multi-camera model. Neither
// hypothesis can change which sources, stencil samples or scales are used.
#pragma once
#include "paired_decision.h"
namespace idpe::adaptive::decision {
struct Observation {
    float4 old,model;
    float2 value;
};
struct Grid {
    int w,h,step;
    Observation* obs;
    GD int id(int x,int y,int ref)const{return (ref*h+y)*w+x;}
    GD int center(int grid)const{return grid*step+step/2;}
};
GD float4 native(float4 p,int step,int dx,int dy){
    p=move(p,shift(dx,step),shift(dy,step));
    p.y/=step;p.z/=step;return p;
}
struct View {
    float weight,error;
};
GD View support(Ray r,float4 p,Field field,const Link& link){
    auto h=link.project(r.x,r.y,p.x);
    if(!r.g.contains(h) || link.sensitivity(h)*p.x*(1<<r.g.step)<12.f)return {};
    float2 uv=pixel(h);
    int x=clipped(__float2int_rn(uv.x),r.g.w),y=clipped(__float2int_rn(uv.y),r.g.h);
    auto q=move(field.plane[r.g.at(link.other,x,y)],uv.x-x,uv.y-y);
    float error=(q.x*h.z-p.x)/p.x;
    auto n=r.lens().toWorld(r.x,r.y,p);
    auto d=r.g.nodes[link.other].lens.dir(uv.x,uv.y);
    float facing=-dot3(vec(n.x,n.y,n.z),d)*rsqrtf(dot3(d,d));
    return {angleWeight(facing,h.z),error};
}
GD bool select(Ray r,float4 a,float4 b,Field field,Settings s,mutual::Members& chosen){
    int lane=threadIdx.x;
    float weight=0;
    if(lane<min(s.peakViews,r.lens().count)){
        auto& link=r.node().link[lane];
        auto u=support(r,a,field,link),v=support(r,b,field,link);
        weight=shared(u.weight,v.weight,u.error,v.error);
    }
    unsigned key=weight>0?(__float_as_uint(weight)&~31u)|(31u-lane):0u;
    chosen.mass[0]=1;
    #pragma unroll
    for(int j=0;j<mutual::views-1;j++){
        unsigned best=__reduce_max_sync(0xffffffffu,key);
        int slot=31-(best&31u);
        chosen.slot[j]=best?slot:-1;
        float w=__shfl_sync(0xffffffffu,weight,slot);
        chosen.mass[j+1]=best?sqrtf(w):0.f;
        if(lane==slot)key=0;
    }
    return chosen.slot[0]>=0;
}
template<bool pairwise>
__global__ void score(Geometry g,Geometry full,Grid grid,Field old,Field updated,Settings s,mutual::Footprints pyramid){
    int i=4*blockIdx.x+threadIdx.y,j=blockIdx.y,ref=blockIdx.z;
    if(i>=grid.w)return;
    int x=grid.center(i),y=grid.center(j);
    auto& dst=grid.obs[grid.id(i,j,ref)];
    if(!threadIdx.x)dst={};
    if(!g.in(x,y))return;
    Ray sample{g,x,y,ref};
    int id=sample.id();
    if(updated.quality[id]!=124)return;
    auto a=old.plane[id],b=updated.plane[id];
    if(!legal(sample,a) || !legal(sample,b))return;
    int step=1<<g.step,offset=step/2;
    Ray r{full,x*step+offset,y*step+offset,ref};
    int border=5*pyramid.coarse+1;
    if(r.x<border || r.x>=full.w-border || r.y<border || r.y>=full.h-border)return;
    mutual::Members group;
    if(!select(sample,a,b,old,s,group))return;
    float4 candidates[2]={native(a,step,offset,offset),native(b,step,offset,offset)};
    float value[2];
    if(!mutual::evaluateLevels<pairwise>(r,group,pyramid,candidates,2,s.peakBeta,value))return;
    if(!threadIdx.x)dst={a,b,make_float2(value[0],value[1])};
}
// All reads of neighbors use the immutable result of the first kernel.
// A vote is local to BOTH surfaces in inverse depth, preserving boundaries.
__global__ void apply(Geometry g,Grid grid,Field old,Field updated,Settings s,unsigned* count){
    auto r=threadRay(g);
    if(!g.in(r.x,r.y))return;
    int idx=r.id();
    if(updated.quality[idx]!=124)return;
    float4 a=old.plane[idx],b=updated.plane[idx];
    float u=(r.x-grid.step/2)/float(grid.step),v=(r.y-grid.step/2)/float(grid.step);
    int i=__float2int_rd(u),j=__float2int_rd(v);
    Decision d;
    #pragma unroll
    for(int k=0;k<4;k++){
        int x=i+(k&1),y=j+(k>>1);
        float w=(1.f-fabsf(u-x))*(1.f-fabsf(v-y));
        if(w<=0 || x<0 || y<0 || x>=grid.w || y>=grid.h)continue;
        auto m=grid.obs[grid.id(x,y,r.ref)];
        int dx=r.x-grid.center(x),dy=r.y-grid.center(y);
        w*=compatibility(move(m.old,dx,dy).x,a.x,s.challengeBand);
        w*=compatibility(move(m.model,dx,dy).x,b.x,s.challengeBand);
        d.add(m.value.x,m.value.y,w);
    }
    int action=d.choose(s.challengeMargin,mutual::likelihood(.2f,s.peakBeta));
    if(action>0){
        if(s.challenge<=2)updated.set(idx,a,old.views[idx],old.quality[idx]);
        else updated.quality[idx]=117;
    }
    if(count){
        unsigned active=__activemask(),same=__match_any_sync(active,action);
        if(__ffs(same)==threadIdx.x+1)atomicAdd(count+action+1,__popc(same));
    }
}
}
namespace idpe::adaptive {
void challengeModels(Geometry g,Field old,Field updated,Settings s,Runtime& time,const std::vector<std::unique_ptr<Level>>& pyramid){
    Geometry full=pyramid[0]->g;
    mutual::Footprints maps{{full.image,pyramid[2]->g.image,pyramid[s.peakWide]->g.image},1<<s.peakWide};
    int w=up(g.w,s.challengeStep),h=up(g.h,s.challengeStep);
    Buffer<decision::Observation> records(size_t(w)*h*g.m);
    decision::Grid grid{w,h,s.challengeStep,records.get()};
    Buffer<unsigned> count;
    if(s.profile){count.reset(3);count.fill();}
    dim3 blocks(up(w,4),h,g.m),threads(32,4);
    if(s.challenge&1)decision::score<false><<<blocks,threads>>>(g,full,grid,old,updated,s,maps);
    else decision::score<true><<<blocks,threads>>>(g,full,grid,old,updated,s,maps);
    CUDA(cudaGetLastError());time.mark("paired_models",g.step);
    decision::apply<<<g.blocks(),threads>>>(g,grid,old,updated,s,count.get());
    CUDA(cudaGetLastError());time.mark("paired_vote",g.step);
    if(s.profile){
        unsigned v[3];count.read(v);
        std::cout<<"paired models supported "<<v[0]<<" ambiguous "<<v[1]<<" challenged "<<v[2]<<std::endl;
    }
}
}
