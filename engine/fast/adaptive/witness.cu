// Cross-check a newly fitted plane against the state from BEFORE fitting.
// Keep that state immutable until all references have made their decision.
#include "tangent.cuh"
#include "witness.h"
#include "footprint.cuh"
#include <iostream>
namespace idpe::adaptive {
namespace {
using witness::Sample;
__global__ void recordTies(Geometry g,Tiles t,Field in,Sample* ties,Settings s){
    Ray r=threadRay(g);
    if(!g.in(r.x,r.y))return;
    auto q=check(r,in,t,s);
    float lever=0;
    int only=-1;
    for(unsigned mask=q.mask;mask;mask&=mask-1){
        int j=__ffs(mask)-1;
        auto& link=r.node().link[j];
        if(__popc(q.mask)==1)only=link.other;
        lever=fmaxf(lever,q.rho*r.disp(j,q.rho));
    }
    float weight=q.mask && q.strength>.12f?fminf(q.strength,1.f):0.f;
    if(only>=0)weight*=.60f;
    ties[r.id()]={q.rho,weight,witness::width(lever),only};
}
__global__ void validateModels(Geometry g,Field before,Field current,Tiles t,const Sample* ties,Settings s,unsigned* count){
    auto r=threadRay(g);
    if(!g.in(r.x,r.y))return;
    int idx=r.id(),q=current.quality[idx];
    if(q!=124 && q!=123)return;
    if(q!=124 && !(s.witnessSet&1))return;
    if(q==124 && !(s.witnessSet&2))return;
    auto p=current.plane[idx];
    auto m=ties[idx];
    witness::Votes votes;
    votes.add(m.rho,p.x,m.weight,m.sigma*s.witnessWidth,true);
    for(int j=0;j<t.count;j++){
        int k=t.at(r.ref,r.x,r.y,j);
        if(k==255)break;
        auto& other=r.node().link[k];
        auto h=other.project(r.x,r.y,p.x);
        if(!g.contains(h))continue;
        auto f=pixel(h);
        int x=clipped(__float2int_rn(f.x),g.w),y=clipped(__float2int_rn(f.y),g.h);
        int z=g.at(other.other,x,y);
        auto observation=ties[z];
        // Discount a vote supported only by the originating reference.
        float weight=observation.only==r.ref?.16f*observation.weight:observation.weight;
        if(!weight)continue;
        auto local=before.plane[z];
        float measured=observation.rho+local.y*(f.x-x)+local.z*(f.y-y);
        votes.add(measured,p.x/h.z,weight,observation.sigma*s.witnessWidth,false);
    }
    int action=votes.decision(s.witness,s.witnessMin);
    if(s.foreshorten && !action){
        float quality=conditioning::secondRatio(r,p);
        if(quality<s.foreshortenMin){
            if(s.foreshorten==1)action=1;
            else if(s.foreshorten==2)action=2;
            else{
                float need=s.witnessMin*fminf(4.f,s.foreshortenMin/fmaxf(.01f,quality));
                action=votes.decision(s.foreshorten==3?3:5,need);
            }
        }
    }
    if(action==1)current.set(idx,before.plane[idx],before.views[idx],before.quality[idx]);
    else if(action==2)current.set(idx,p,current.views[idx],117);
    if(count){
        int bucket=(q==124?3:0)+action;
        auto active=__activemask();
        unsigned same=__match_any_sync(active,bucket);
        if(__ffs(same)==threadIdx.x+1)atomicAdd(count+bucket,__popc(same));
    }
}
}
void verifyModels(Geometry g,Tiles t,Field before,Field after,Settings s,Runtime& time){
    Buffer<Sample> ties(g.size());
    Buffer<unsigned> count;
    if(s.profile){count.reset(6);count.fill();}
    recordTies<<<g.blocks(),dim3(32,4)>>>(g,t,before,ties.get(),s);
    time.mark("prior_ties",g.step);
    validateModels<<<g.blocks(),dim3(32,4)>>>(g,before,after,t,ties.get(),s,count.get());
    time.mark("validate_planes",g.step);
    if(s.profile){
        unsigned v[6];count.read(v);
        std::cout<<"witness kept restored released ground "<<v[0]<<" "<<v[1]<<" "<<v[2]
                 <<" models "<<v[3]<<" "<<v[4]<<" "<<v[5]<<std::endl;
    }
}
}
