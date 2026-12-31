#pragma once
#include <cmath>
#ifdef __CUDACC__
#define MARGINAL_INLINE __host__ __device__ __forceinline__
#else
#define MARGINAL_INLINE inline
#endif
namespace idpe::adaptive::visibility {
MARGINAL_INLINE float pairLogRatio(float correlation){
    constexpr float r=.65f,dimension=8.f;
    constexpr float den=1.f-r*r;
    float c=fminf(1.f,fmaxf(-1.f,correlation));
    return -.5f*dimension*(logf(den)+2*r*(r-c)/den);
}
// Independent reference edges. Sum likelihood ratios over all nonempty
// visible-source subsets with the uniform subset prior. n <= 4.
struct Marginal {
    float soft=0,correlations=0;
    int count=0;
    MARGINAL_INLINE void add(float c){
        soft+=log1pf(expf(pairLogRatio(c)));
        correlations+=c;
        ++count;
    }
    MARGINAL_INLINE float score()const{
        return count?logf(expm1f(soft))-logf(float((1u<<count)-1)):0.f;
    }
    MARGINAL_INLINE float reference()const{return count?6.f*correlations/count:0.f;}
};
MARGINAL_INLINE float support(float contributors,float squaredDistance,float squaredRadius){
    return logf(contributors)-log1pf(squaredDistance/squaredRadius);
}
}
#undef MARGINAL_INLINE
