// Direction-independent support for one plane in a calibrated capture.
// Counts are confidence-weighted, distances relative to the mean camera
// depth of the plane inliers, and spread is an area in those units.
#pragma once
#include <cmath>
#ifdef __CUDACC__
#define E_INLINE __host__ __device__ __forceinline__
#else
#define E_INLINE inline
#endif
namespace idpe::adaptive::envelope {
struct Support {
    float total,close,window,behind,spread,clearance,scatter;
    E_INLINE float score(float regularity)const{
        if(!(total>0 && close>0 && window>=close && behind>=0 && spread>0 && clearance>0))return 0;
        // Under a locally uniform depth residual the expected ratio is 1/6.
        float peak=fmaxf(0.f,(6.f*close-window)/(5.f*window));
        float population=close/(close+.006f*total+8.f);
        float cover=spread/(spread+.04f);
        float oneSide=total/(total+36.f*behind);
        float aligned=1.f;
        if(regularity>0) {
            float ratio=scatter/(regularity*clearance);
            aligned=1.f/(1.f+ratio*ratio);
        }
        return sqrtf(peak*cover)*oneSide*population*aligned;
    }
};
struct Quantiles {
    int lower,median,upper;
    E_INLINE static Quantiles read(const unsigned* bins) {
        unsigned total=0;
        for(int i=0;i<256;i++)total+=bins[i];
        if(!total)return {0,0,0};
        unsigned sum=0;
        int a=-1,b=-1;
        for(int i=0;i<256;i++){
            sum+=bins[i];
            if(a<0 && 5*sum>=total)a=i;
            if(b<0 && 2*sum>=total)b=i;
            if(5*sum>=4*total)return {a,b,i};
        }
        return {a,b,255};
    }
};
}
#undef E_INLINE
