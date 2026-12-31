// Sufficient statistics of a warp of projected luma pairs. Maximal value
// 2040 * 32 = 65280, so even the products of sums fit in 32 unsigned bits.
// Q3 preserves fractional texel values. This rounding is an explicit part of
// this experimental score, common to all execution controls.
#pragma once
#include <cmath>
#include <cstdint>
#ifdef __CUDACC__
#define BAND_HD __host__ __device__ __forceinline__
#else
#define BAND_HD inline
#endif
namespace idpe::adaptive::band {
using U=uint32_t;
constexpr U unit=8,limit=255*unit,maxSize=32;
static_assert(uint64_t(limit)*limit*maxSize*maxSize<=UINT32_MAX);
BAND_HD U quantize(float x) {
#ifdef __CUDA_ARCH__
    return __float2uint_rn(fminf(255.f,fmaxf(x,0.f))*unit);
#else
    return U(nearbyintf(fminf(255.f,fmaxf(x,0.f))*unit));
#endif
}
struct Moments {
    U x=0,y=0,xx=0,yy=0,xy=0,n=0;
    BAND_HD void append(U a,U b){
        n++;x+=a;y+=b;xx+=a*a;yy+=b*b;xy+=a*b;
    }
    BAND_HD void merge(Moments a){
        x+=a.x;y+=a.y;xx+=a.xx;yy+=a.yy;xy+=a.xy;n+=a.n;
    }
    BAND_HD float corr()const{
        if(n<2)return 0.f;
        U ax=n*xx-x*x,ay=n*yy-y*y;
        U a=n*xy,b=x*y;
        float cov=a>=b?float(a-b):-float(b-a);
        float floor=float((12*n)*(12*n)); // sigma = 1.5 in luma
        float norm=(float(ax)+floor)*(float(ay)+floor);
        return cov/sqrtf(norm);
    }
};
struct Evidence {
    float a=0,b=0,lowA=0,highA=0,lowB=0,highB=0;
    int m=0;
    BAND_HD void add(float x,float y,float xl,float xh,float yl,float yh){
        m++;a+=x;b+=y;lowA+=xl;highA+=xh;lowB+=yl;highB+=yh;
    }
    BAND_HD float local(float factor)const{
        return (a+factor*(a-fmaxf(lowA,highA)))/float(m?m:1);
    }
    BAND_HD float fitted(float factor)const{
        return (b+factor*(b-fmaxf(lowB,highB)))/float(m?m:1);
    }
    // Keep, restore the immutable DPE state, or release a held plane.
    BAND_HD int decide(int policy,float weight,float margin,float minimum)const{
        float old=local(weight),model=fitted(weight);
        bool evidence=m>=2;
        if(evidence && old>model+margin && old>minimum)return 1;
        if(policy==0 || (evidence && model>=minimum))return 0;
        if(policy==1)return 1;
        if(policy==2)return 2;
        return evidence?1:2;
    }
};
}
#undef BAND_HD
