#pragma once
// Exact logical counts in a separate instrumented build. They count source
// texture instructions only, not reference, geometry or cache traffic.
#ifdef IDPE_COUNT
namespace audit {
constexpr int slots=32768,types=6;
__device__ unsigned long long hits[types*slots];
__device__ __forceinline__ void add(int kind,int count){
    unsigned active=__activemask();
    int rank=(threadIdx.x+blockDim.x*threadIdx.y)&31;
    if(rank==__ffs(active)-1) {
        int stripe=(blockIdx.y*gridDim.x+blockIdx.x)&(slots-1);
        atomicAdd(hits+slots*kind+stripe,static_cast<unsigned long long>(count*__popc(active)));
    }
}
inline void reset(){
    void *p;
    CUDA(cudaGetSymbolAddress(&p,hits));
    CUDA(cudaMemset(p,0,types*slots*sizeof(unsigned long long)));
}
inline void report(){
    const char *names[]={"general36","general9","strong36","weak36","weak9","probe36"};
    std::vector<unsigned long long> values(slots*types);
    CUDA(cudaMemcpyFromSymbol(values.data(),hits,values.size()*sizeof(unsigned long long)));
    unsigned long long total=0;
    std::cout<<"source_taps";
    for(int j=0;j<types;j++){
        unsigned long long sum=0;
        for(int i=0;i<slots;i++)sum+=values[j*slots+i];
        total+=sum;
        std::cout<<" "<<names[j]<<"="<<sum;
    }
    std::cout<<" total="<<total<<std::endl;
}
}
#define RECORD_TAPS(K,N) audit::add(K,N)
#else
#define RECORD_TAPS(K,N) ((void)0)
#endif
