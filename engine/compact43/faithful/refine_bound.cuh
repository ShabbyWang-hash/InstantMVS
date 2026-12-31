// Five independent trials of the current weak plane. Accumulate exact
// prefix terms and geometric lower bounds in pair-list order. Highest
// weight views can be probed first, with no change to addition order.
#pragma once
namespace idpe {
template<class R>
__device__ __forceinline__ float boundedTrials(const MatrixLane& m,const R& ray,
               unsigned mask,float4 q,bool valid,float best,int probes,float* data){
    auto h=ray.h;
    auto& g=ray.g;
    auto& ev=*ray.ev;
    auto par=h->params;
    int active=__popc(mask);
    if(!active || !(best>0))return FLT_MAX;
    int rank=0;
    if(probes){
        #pragma unroll
        for(int k=0;k<16;k++){
            float other=g.at(ray.wt,k);
            rank+=other>ray.wt || (other==ray.wt && k<m.lane);
        }
    }
    unsigned early=g.vote(ray.wt>0 && rank<probes);
    float floor=(!ev.stride || ev.patch[0].var<1e-5f)?.5f:0.f;
    float bound=0;
    // Share one 80-float array. A cell holds an already evaluated
    // weighted term or the unweighted geometry for an unresolved cell.
    __syncwarp();
    int k=m.lane%5;
    #pragma unroll 1
    for(int t=0;t<active;t+=6){
        int col=t+m.lane/5;
        int j=sourceAtRank(mask,col);
        float w=g.at(ray.wt,j),term=0;
        if(m.lane<30 && col<active && valid){
            float geom=par->geom_consistency?ComputeGeomConsistencyCost(ray.p,j+1,q,h):0.f;
            bool probe=early&(1u<<j);
            float val;
            if(probe)val=ev.score(j+1,q,h);
            else{
                auto H=transform(effectivePlane(q,h->cameras_cuda[0]),g_pair[j+1]);
                val=H.outside(ray.p.x,ray.p.y,h->width,h->height)?2.f:floor;
            }
            if(par->geom_consistency)val+=par->geom_factor*geom;
            term=w*val;
            data[5*j+k]=probe?term:geom;
        }
        #pragma unroll
        for(int i=0;i<6;i++)bound+=g.at(term,5*i+k);
    }
    // A small guard retains ambiguous cases across fast-math compilers.
    // A nonfinite bound is never sufficient evidence for rejecting a trial.
    bool possible=m.lane<5 && valid && !(bound/ray.norm>best+2.e-5f);
    unsigned candidates=g.vote(possible);
    if(!candidates)return FLT_MAX;
    unsigned late=mask&~early;
    int n=__popc(candidates),tasks=__popc(late)*n;
    __syncwarp();
    #pragma unroll 1
    for(int base=0;base<tasks;base+=32){
        int id=base+m.lane;
        int col=id/n,row=id-col*n;
        int key=sourceAtRank(candidates,row);
        int j=sourceAtRank(late,col);
        float4 trial=broadcastPlane(q,key);
        float w=g.at(ray.wt,j);
        if(id<tasks){
            float geom=data[5*j+key];
            float val=ev.score(j+1,trial,h);
            if(par->geom_consistency)val+=par->geom_factor*geom;
            data[5*j+key]=w*val;
        }
    }
    __syncwarp();
    if(!possible)return FLT_MAX;
    float result=0;
    #pragma unroll 1
    for(unsigned remaining=mask;remaining;remaining&=remaining-1){
        int j=__ffs(remaining)-1;
        result+=data[5*j+k];
    }
    return result/ray.norm;
}
}
