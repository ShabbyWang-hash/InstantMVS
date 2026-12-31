// Compare a fixed set of five views under every proposed displacement.
#pragma once
#include <cmath>
#ifdef __CUDACC__
#define MP_INLINE __host__ __device__ __forceinline__
#else
#define MP_INLINE inline
#endif
namespace idpe::adaptive::mutual {
MP_INLINE float clip(float t,float a=0,float b=1){return fmaxf(a,fminf(b,t));}
MP_INLINE float likelihood(float r,float beta){
    return beta/(beta+1.f-clip(r,-1,1));
}
struct Votes {
    float sum=0,total=0;
    MP_INLINE void add(int i,float r,float mass,float beta,bool joint){
        if(!(mass>0))return;
        if(joint){
            sum+=mass*likelihood(r,beta);total+=mass;
        }else if(i==0){
            float w=clip(r+1.05f,.15f,1.f);
            sum+=r*w;total+=w;
        }
    }
    MP_INLINE float result(float beta,bool joint)const{
        if(!(total>0))return 0;
        return joint ? sum/total : likelihood(sum/total,beta);
    }
};
struct Peak {float delta=0,weight=0;};
MP_INLINE Peak estimate(const float* score,float prior,float beta){
    // Both rules have been mapped to the same bounded affinity range.
    float mid=score[2];
    int k=score[1]>mid+prior && score[1]>=score[3]?1:score[3]>mid+prior?3:2;
    float a=score[k-1],b=score[k],c=score[k+1];
    float curv=2*b-a-c;
    float shoulder=fmaxf(score[0],score[4]);
    float background=likelihood(0,beta);
    if(!(b>background && b>shoulder && curv>0))return {};
    float offset=.5f*(c-a)/(curv+2*prior);
    float weight=clip((b-background)/(1.f-background)*2.5f)*clip((b-shoulder)*12.f)*clip(curv*16.f);
    return {float(k-2)+clip(offset,-.5f,.5f),weight};
}
}
#undef MP_INLINE
