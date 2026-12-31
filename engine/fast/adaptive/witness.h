#pragma once
#include <cmath>
#ifdef __CUDACC__
#define WITNESS_INLINE __host__ __device__ __forceinline__
#else
#define WITNESS_INLINE inline
#endif
namespace idpe::adaptive::witness {
// The signed difference is in inverse depth. A smaller observation
// implies a surface behind the candidate, so this is a free-space vote.
// A larger observation can be an occluder in any OTHER camera.
struct Sample {
    float rho,weight,sigma;
    int only; // index when there is precisely one corroborating camera, -1 otherwise
};
WITNESS_INLINE float width(float sensitivity) {
    // Pixels of displacement per unit *relative* inverse depth.
    return fminf(.012f,fmaxf(.00135f,.65f/fmaxf(1.f,sensitivity)));
}
struct Votes {
    float support=0,free=0,occlusion=0;
    int clear=0,seen=0;
    WITNESS_INLINE void add(float measured,float expected,float weight,float relative,bool self) {
        if(!(weight>0 && measured>0 && expected>0 && relative>0))return;
        float e=(measured-expected)/(relative*expected);
        if(fabsf(e)<1.5f) {
            support+=weight/(1.f+e*e);
            seen++;
        }else if(e<-2.5f){
            free+=weight;
            clear+=weight>=.26f;
        }else if(self && e>2.5f){
            occlusion=fmaxf(occlusion,weight);
        }
    }
    // 0 retain, 1 restore original observation, 2 release for fine search.
    WITNESS_INLINE int decision(int mode,float minimum)const{
        if(occlusion>.48f || (clear>=2 && free>.65f+1.5f*support))return 1;
        if(mode==1)return 0;
        bool sparse=support<minimum+.45f*free;
        if(mode==2)return sparse && free>.28f;
        if(mode==3)return sparse;
        if(mode==4)return sparse?2:0;
        return sparse && !seen?1:sparse?2:0;
    }
};
}
#undef WITNESS_INLINE
