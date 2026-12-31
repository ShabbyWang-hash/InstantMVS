// Compile only in the diagnostic build. Replay each currently reachable
// hypothesis by the same scalar control flow as groupNeighbours. Separate
// the effects of per-triangle residual arithmetic from the winner reduction.
#pragma once
namespace idpe::trial_diagnostic {
constexpr int n=12,stripes=4096;
__device__ unsigned counters[n*stripes];
__device__ __forceinline__ void mark(int index,unsigned count=1){
    atomicAdd(&counters[n*(blockIdx.x&(stripes-1))+index],count);
}
__device__ __forceinline__ bool equal(float a,float b){
    return __float_as_uint(a)==__float_as_uint(b) || (isnan(a) && isnan(b));
}
__device__ __forceinline__ void compare(
    trial_batch::State initial,const trial_batch::State& actual,int winner,
    unsigned mask,unsigned inside,unsigned agree,int hits,float error,
    float4 hypothesis,int total,Observation center,Observation a,Observation b,float threshold){
    int lane=threadIdx.x;
    constexpr unsigned warp=~0u;
    if(!lane){mark(0);mark(1,__popc(mask));}
    // Check both inputs to the fixed-threshold reduction. A difference
    // can occur even on a slot later rejected by a gate.
    int altHits=0;
    float altError=FLT_MAX;
    for(unsigned list=mask;list;list&=list-1){
        int k=__ffs(list)-1;
        auto q=broadcastPlane(hypothesis,k);
        if(!nonzeroPlane(q))continue;
        float x=lane<total?a.residual(q):FLT_MAX;
        float y=lane+32<total?b.residual(q):FLT_MAX;
        int count=countBelow(x,y,threshold);
        if(lane==k){altHits=count;altError=center.residual(q);}
    }
    if(mask&(1u<<lane)){
        if(hits!=altHits)mark(2);
        if(!equal(error,altError))mark(3);
    }
    auto test=initial;
    int same=trial_batch::advance(test,mask,inside,agree,altHits,altError);
    if(!lane){
        if(same!=winner)mark(4);
        if(test.maximum!=actual.maximum || test.remaining!=actual.remaining || test.containment!=actual.containment ||
           test.normals!=actual.normals || !equal(test.error,actual.error))mark(5);
    }
    // Literal serial gates and trial consumption, applied to the very
    // numbers received by the prefix algorithm, including degenerate slots.
    auto s=initial;
    int found=-1;
    while(mask && s.remaining){
        int k=__ffs(mask)-1;
        mask&=mask-1;--s.remaining;
        int support=__shfl_sync(warp,hits,k);
        float loss=__shfl_sync(warp,error,k);
        if(support<6 || support<s.maximum)continue;
        if(inside&(1u<<k)){s.containment=true;mask&=inside;}
        if(support==s.maximum && !(loss<s.error))continue;
        found=k;s.error=loss;
        if(support==s.maximum)continue;
        if(agree&(1u<<k)){s.normals=true;mask&=agree;}
        s.maximum=support;
    }
    if(!lane){
        if(found!=winner)mark(6);
        if(s.maximum!=actual.maximum)mark(7);
        if(s.remaining!=actual.remaining)mark(8);
        if(!equal(s.error,actual.error))mark(9);
        if(s.containment!=actual.containment)mark(10);
        if(s.normals!=actual.normals)mark(11);
    }
}
inline void reset(){
    void* p;
    CUDA(cudaGetSymbolAddress(&p,counters));
    CUDA(cudaMemset(p,0,sizeof(counters)));
}
inline void report(){
    std::vector<unsigned> values(n*stripes);
    CUDA(cudaMemcpyFromSymbol(values.data(),counters,sizeof(counters)));
    const char* labels[n]={"batches","slots","arithmetic_support","arithmetic_error",
        "arithmetic_winner","arithmetic_state","reduction_winner","reduction_count",
        "reduction_budget","reduction_error","reduction_triangle","reduction_normal"};
    std::cout<<"trial_check";
    for(int j=0;j<n;j++){
        unsigned long long sum=0;
        for(int i=0;i<stripes;i++)sum+=values[n*i+j];
        std::cout<<" "<<labels[j]<<"="<<sum;
    }
    std::cout<<std::endl;
}
}
