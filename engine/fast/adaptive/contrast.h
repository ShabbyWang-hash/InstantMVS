#pragma once
#include <cstdint>
#include <cmath>
#include <cstring>
#ifdef __CUDACC__
#define CONTRAST_INLINE __host__ __device__ __forceinline__
#else
#define CONTRAST_INLINE inline
#endif
namespace idpe::adaptive::contrast {
struct Descriptor {
    float c,x,y,b;
    CONTRAST_INLINE float power()const{return x*x+y*y+b*b;}
    CONTRAST_INLINE float similarity(Descriptor s)const{
        float corr=2*(x*s.x+y*s.y+b*s.b);
        float change=(c-s.c)/(10+.065f*c);
        return fmaxf(0,corr)/((power()+s.power()+196)*(1+change*change));
    }
};
// One monotone key per positive peak. Reduce integer keys to move *both*
// rank and location with one warp instruction. Bits 0..9 store the reverse
// bin index. Quantization changes scores by less than 2^-13 relative for
// positive normal values. Only use this key for proposals.
CONTRAST_INLINE unsigned key(float score,int bin){
    if(!(score>0))return 0u;
#ifdef __CUDA_ARCH__
    unsigned u=__float_as_uint(score);
#else
    unsigned u;
    std::memcpy(&u,&score,sizeof(u));
#endif
    return (u&~1023u)|(1023u-unsigned(bin));
}
CONTRAST_INLINE int index(unsigned packed){return int(1023u-(packed&1023u));}
CONTRAST_INLINE unsigned larger(unsigned a,unsigned b){return a>b?a:b;}
CONTRAST_INLINE unsigned smaller(unsigned a,unsigned b){return a<b?a:b;}
struct Peaks {
    unsigned a=0,b=0,c=0,d=0;
    CONTRAST_INLINE void add(unsigned u){
        unsigned v=smaller(a,u);a=larger(a,u);
        u=smaller(b,v);b=larger(b,v);
        v=smaller(c,u);c=larger(c,u);
        d=larger(d,v);
    }
    CONTRAST_INLINE void remove(unsigned best){
        if(a==best){a=b;b=c;c=d;d=0;}
    }
};
CONTRAST_INLINE unsigned local(float left,float center,float right,int idx){
    return (center>=left&&center>right)?key(center,idx):0u;
}
}
#undef CONTRAST_INLINE
