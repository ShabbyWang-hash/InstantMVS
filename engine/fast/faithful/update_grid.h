// Position a fixed number of update sites on the next observation grid.
// The last two levels use the pixel origin of the DPE implementation.
#pragma once
#include <stdexcept>
#if defined(__CUDACC__)
#define IDPE_BOTH __device__ __host__ __forceinline__
#else
#define IDPE_BOTH inline
#endif
namespace idpe::updates {
struct Domain {
    int qw,qh,w,h,quota,pattern,ref;
    IDPE_BOTH static unsigned mix(unsigned x) {
        x^=x>>16;x*=0x7feb352du;x^=x>>15;x*=0x846ca68bu;
        return x^(x>>16);
    }
    // Nearest integer with ties to the right. With children >= parents,
    // the forward map is injective, even for rounded image sizes.
    IDPE_BOTH static int nearest(int x,int source,int dest){
        int y=int(((2LL*x)*dest+source)/(2LL*source));
        return y>=dest?dest-1:y;
    }
    IDPE_BOTH bool chosen(int a,int b) const{
        if(quota==4)return true;
        if(!quota)return false;
        int parity=2*(b&1)+(a&1);
        unsigned id=unsigned(ref)*0x9e3779b9u+0x915f26c1u;
        if(pattern)id+=unsigned((a>>1)+((qw+1)>>1)*(b>>1))*0x85ebca6bu;
        // The first quota classes in a permutation of the four positions.
        // Pattern 0 repeats this choice over the image. Pattern 1 redraws
        // once per 2x2 tile. All masks remain fixed across camera passes.
        unsigned z=mix(id);
        int one=z&3u;
        if(parity==one)return true;
        int rest=int((z>>2)%3u);
        int two=rest+(rest>=one);
        if(parity==two)return quota>=2;
        int rank=parity-(one<parity)-(two<parity);
        return quota>=3 && rank==int((z>>4)&1u);
    }
    IDPE_BOTH int child(int x,int y)const{
        return nearest(y,qh,h)*w+nearest(x,qw,w);
    }
    IDPE_BOTH bool active(int i)const{
        int a=nearest(i%w,w,qw),b=nearest(i/w,h,qh);
        return child(a,b)==i&&chosen(a,b);
    }
};
struct Settings {
    // 1 solve only chosen sites. 2 solve everyone, retain chosen after
    // each visit. 3 solve everyone, retain chosen only before readout.
    int policy=0,quota=4,pattern=0;
    bool priority=false;
    bool enabled()const{return policy!=0;}
    void check()const {
        if(policy<0||policy>3||quota<0||quota>4||pattern<0||pattern>1||
            (!policy&&(quota!=4||pattern||priority)))throw std::runtime_error("invalid update plan");
    }
};
inline Settings plan;
}
#undef IDPE_BOTH
