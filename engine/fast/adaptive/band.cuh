// Verify the field before a global fit and the newly estimated surface
// on a matched footprint. One lane supplies one measurement. Other lanes
// holding the same estimated physical surface share the required moments.
#pragma once
#include "band.h"
namespace idpe::adaptive::band {
constexpr U full=0xffffffffu;
struct Pair {U low,high;};
struct Projected {
    float u,v,dx,dy;
    GD bool legal(Geometry g)const {
        return u>=fabsf(dx)+.5f && v>=fabsf(dy)+.5f &&
               u<g.w-fabsf(dx)-1.5f && v<g.h-fabsf(dy)-1.5f;
    }
};
GD Projected projection(const Link& rel,int x,int y,float rho,float shift){
    auto p=rel.project(x,y,rho);
    if(!(rho>0 && p.z>0))return {-1,-1,0,0};
    float u=p.x/p.z,v=p.y/p.z;
    float dx=rel.shift.x-rel.shift.z*u,dy=rel.shift.y-rel.shift.z*v;
    float r=dx*dx+dy*dy;
    if(!(r>1.e-10f))return {-1,-1,0,0};
    float a=shift*rsqrtf(r);
    return {u,v,dx*a,dy*a};
}
template<bool Fine> GD Pair sample(Geometry g,Geometry native,int v,float x,float y,float step){
    U lo=quantize(g.gray(v,x,y));
    U hi=Fine?quantize(native.gray(v,(x+.5f)*step-.5f,(y+.5f)*step-.5f)):0;
    return {lo,hi};
}
// The reference moments and membership are invariant across both
// hypotheses and all three offsets. The scalar check uses identical
// quantized observations but enumerates participants in lane order.
template<bool Scalar> GD U sum(U mask,U value){
    if constexpr(!Scalar)return __reduce_add_sync(mask,value);
    else{
        U s=0;
        for(U left=mask;left;left&=left-1)s+=__shfl_sync(mask,value,__ffs(left)-1);
        return s;
    }
}
struct Ref {
    U x,total,squared,n;
};
template<bool Scalar> GD Ref stats(U mask,U x,U n){
    return {x,sum<Scalar>(mask,x),sum<Scalar>(mask,x*x),n};
}
template<bool Scalar> GD float compare(U mask,Ref r,U y){
    Moments t{r.total,sum<Scalar>(mask,y),r.squared,sum<Scalar>(mask,y*y),sum<Scalar>(mask,r.x*y),r.n};
    return t.corr();
}
template<bool Fine,bool Scalar> GD float measure(U members,bool valid,Ref low,Ref high,Geometry g,Geometry native,
                                    int view,Projected p,int offset,float step){
    Pair y=valid?sample<Fine>(g,native,view,p.u+offset*p.dx,p.v+offset*p.dy,step):Pair{};
    float a=compare<Scalar>(members,low,y.low);
    if constexpr(Fine)return .5f*(a+compare<Scalar>(members,high,y.high));
    return a;
}
template<int Mode,bool Scalar>
__global__ void validate(Geometry g,Geometry native,Field before,Field after,Tiles t,const uchar* group,Settings s,unsigned* counts){
    int lane=threadIdx.x;
    // Every block footprint lies inside one common 16 x 8 camera tile.
    int bx=8*blockIdx.x,by=16*blockIdx.y+4*threadIdx.y;
    if(by>=g.h)return;
    int x=bx+lane%8,y=by+lane/8,ref=blockIdx.z;
    bool in=g.in(x,y);
    int idx=in?g.at(ref,x,y):0;
    int key=in?group[idx]:0;
    unsigned members=__match_any_sync(full,key);
    if(!key)return;
    constexpr bool Fine=Mode>=2;
    constexpr bool Peak=Mode>=3;
    auto lens=g.nodes+ref;
    float step=float(1<<g.step);
    float shift=Peak?s.bandOffset/step:0;
    Pair reference=sample<Fine>(g,native,ref,x,y,step);
    float a=before.plane[idx].x,b=after.plane[idx].x;
    Evidence e{};
    for(int j=0;j<min(t.count,s.bandViews);j++){
        int slot=t.at(ref,bx,by,j);
        if(slot==255)break;
        auto& rel=lens->link[slot];
        Projected h=projection(rel,x,y,a,shift),k=projection(rel,x,y,b,shift);
        bool valid=h.legal(g)&&k.legal(g);
        U n=__popc(__ballot_sync(members,valid)&members);
        if(n<U(s.bandMin))continue;
        Ref lo=stats<Scalar>(members,valid?reference.low:0,n);
        Ref hi=Fine?stats<Scalar>(members,valid?reference.high:0,n):Ref{};
        auto score=[&](Projected p,int offset){
            return measure<Fine,Scalar>(members,valid,lo,hi,g,native,rel.other,p,offset,step);
        };
        float ca=score(h,0),cb=score(k,0);
        if constexpr(Peak){
            float al=score(h,-1),ah=score(h,1),bl=score(k,-1),bh=score(k,1);
            e.add(ca,cb,al,ah,bl,bh);
        }else e.add(ca,cb,0,0,0,0);
    }
    int action=e.decide(s.bandPolicy,Peak?s.bandPeak:0.f,s.bandMargin,s.bandFloor);
    if(action==1)after.set(idx,before.plane[idx],before.views[idx],before.quality[idx]);
    else if(action==2)after.quality[idx]=117;
    if(counts && lane==__ffs(members)-1){
        atomicAdd(counts+action,__popc(members));
        atomicAdd(counts+3,1);
        atomicAdd(counts+4,e.m>=2);
        atomicAdd(counts+5,e.m);
    }
}
template<bool Scalar> inline void launch(Geometry g,Geometry full,Field before,Field after,Tiles t,
                                    const uchar* group,Settings s,unsigned* stats){
    dim3 blocks(up(g.w,8),up(g.h,16),g.m),threads(32,4);
    switch(s.band){
    case 1:validate<1,Scalar><<<blocks,threads>>>(g,full,before,after,t,group,s,stats);break;
    case 2:validate<2,Scalar><<<blocks,threads>>>(g,full,before,after,t,group,s,stats);break;
    case 3:validate<3,Scalar><<<blocks,threads>>>(g,full,before,after,t,group,s,stats);break;
    }
}
inline void test(Geometry g,Geometry native,Field before,Field after,Tiles t,const uchar* group,Settings s,Runtime& time){
    Buffer<unsigned> stats;
    if(s.profile){stats.reset(6);stats.fill();}
    if(s.bandScalar)launch<true>(g,native,before,after,t,group,s,stats.get());
    else launch<false>(g,native,before,after,t,group,s,stats.get());
    CUDA(cudaGetLastError());
    time.mark("band",g.step);
    if(s.profile){
        unsigned a[6];stats.read(a);
        std::cout<<"band kept restored released "<<a[0]<<" "<<a[1]<<" "<<a[2]
                 <<" groups verified cameras "<<a[3]<<" "<<a[4]<<" "<<a[5]<<std::endl;
    }
}
}
