// Ordered reduction of a warp of RANSAC hypotheses at a fixed support
// threshold. The algorithm changes the set of allowed trials at most
// twice, when it first requires containment or agreement of normals.
#pragma once
#include <cfloat>
namespace idpe::trial_batch {
constexpr unsigned warp=0xffffffffu;
struct State {
    int maximum,remaining;
    float error;
    bool containment,normals;
};
__device__ __forceinline__ int advance(State& s,unsigned eligible,unsigned inside,unsigned agree,int count,float error){
    const int lane=threadIdx.x&31;
    const unsigned bit=1u<<lane,before=bit-1u;
    // A degenerate hypothesis still consumes a trial. It never updates
    // the incumbent. Counts below six are rejected before either gate.
    count=count>=6?count:0;
    #pragma unroll 1
    for(int step=0;step<2;step++){
        if((s.containment || !(eligible&inside)) && (s.normals || !(eligible&agree)))break;
        int high=eligible&bit?count:0;
        #pragma unroll
        for(int i=1;i<32;i*=2)high=max(high,__shfl_up_sync(warp,high,i));
        int previous=__shfl_up_sync(warp,high,1);
        previous=max(s.maximum,lane?previous:0);
        bool available=bool(eligible&bit) && __popc(eligible&before)<s.remaining;
        bool geometry=available && !s.containment && bool(inside&bit) && count && count>=previous;
        bool normals=available && !s.normals && bool(agree&bit) && count>previous;
        unsigned t=__ballot_sync(warp,geometry);
        unsigned n=__ballot_sync(warp,normals);
        unsigned trigger=t|n;
        if(!trigger)break;
        // Earlier decisions remain committed even if they would fail
        // the new restriction. Recompute the prefix on the reduced set.
        unsigned first=trigger&(-trigger);
        unsigned keep=first|(first-1u);
        if(first&t){s.containment=true;eligible&=keep|inside;}
        if(first&n){s.normals=true;eligible&=keep|agree;}
    }
    unsigned chosen=__ballot_sync(warp,(eligible&bit) && __popc(eligible&before)<s.remaining);
    s.remaining-=__popc(chosen);
    int top=__reduce_max_sync(warp,(chosen&bit)?count:0);
    if(top<6 || top<s.maximum)return -1;
    bool tied=bool(chosen&bit) && count==top;
    int first=__ffs(__ballot_sync(warp,tied))-1;
    float initial=__shfl_sync(warp,error,first);
    // Positive floats have the same order as their unsigned encodings.
    // A NaN on a new record cannot subsequently lose an ordered '<' tie.
    float lowest=__uint_as_float(__reduce_min_sync(warp,
                         tied && error>=0.f?__float_as_uint(error):0x7f800000u));
    unsigned winners=__ballot_sync(warp,tied && error==lowest);
    int winner=__ffs(winners)-1;
    if(top==s.maximum){
        if(!(lowest<s.error))return -1;
    }else if(isnan(initial)){
        winner=first;lowest=initial;
    }
    s.maximum=top;s.error=lowest;
    return winner;
}
}
