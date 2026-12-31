#pragma once
#include <cmath>
#ifdef __CUDACC__
#define RELIEF_INLINE __host__ __device__ __forceinline__
#else
#define RELIEF_INLINE inline
#endif
namespace idpe::adaptive::relief {
constexpr int size=16,center=7,labels=15,stride=16;
RELIEF_INLINE float sat(float v){return fmaxf(0,fminf(v,1));}
struct Joint {
    float signal[size]{},mass=0,squares=0;
    // A common world stencil lets us score all pairs from one vector.
    // Normalize each camera separately, including its contrast.
    RELIEF_INLINE void add(float (&x)[size],float w){
        float m=0;
        #pragma unroll
        for(int i=0;i<size;i++)m+=x[i];
        m*=1.f/size;
        float norm=0;
        #pragma unroll
        for(int i=0;i<size;i++){x[i]-=m;norm+=x[i]*x[i];}
        if(!(norm>4 && w>0))return;
        float length=sqrtf(norm);
        w*=sat(length/9.f);
        mass+=w;squares+=w*w;
        float scale=w/length;
        #pragma unroll
        for(int i=0;i<size;i++)signal[i]+=scale*x[i];
    }
    RELIEF_INLINE float score()const{
        float denom=mass*mass-squares;
        if(!(denom>.0001f && denom>.16f*squares))return -2.f;
        float corr=0;
        #pragma unroll
        for(int i=0;i<size;i++)corr+=signal[i]*signal[i];
        return fminf(1.f,fmaxf(-1.f,(corr-squares)/denom));
    }
};
// Only use a resolved interior optimum. The prior is a penalty at
// the endpoints of a finite search, relative to the measured terrain.
RELIEF_INLINE float update(const float* cost,float prior,float cutoff,float mix,float& confidence){
    float best=-3.f;
    int win=-1;
    #pragma unroll
    for(int i=0;i<labels;i++){
        float t=float(i-center)/center;
        float v=cost[i]-prior*t*t;
        if(v>best){best=v;win=i;}
    }
    confidence=0;
    if(!(win>0 && win<labels-1 && cost[center]>=-1 && best>cutoff))return 0;
    float left=cost[win-1],right=cost[win+1];
    if(left<-1 || right<-1)return 0;
    float gap=best-cost[center];
    if(gap<.004f)return 0;
    float a=(win-center-1.f)/center,b=(win-center+1.f)/center;
    left-=prior*a*a;right-=prior*b*b;
    float h=2*best-left-right;
    if(!(h>.003f))return 0;
    float shift=fminf(.5f,fmaxf(-.5f,.5f*(right-left)/h));
    confidence=sat(6*(best-cutoff))*sat(30*gap);
    return mix*confidence*((win-center)+shift);
}
}
#undef RELIEF_INLINE
