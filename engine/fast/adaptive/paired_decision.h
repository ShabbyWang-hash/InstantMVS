#pragma once
#include <cmath>
#ifdef __CUDACC__
#define PAIR_FN __host__ __device__ __forceinline__
#else
#define PAIR_FN inline
#endif
namespace idpe::adaptive::decision {
// Map a plane at grid pitch 'step' to a native camera ray. This formula
// also covers even centers and the last partial cell of an odd image.
PAIR_FN float shift(int dx,int step){
    return (dx+.5f)/step-.5f;
}
PAIR_FN float angleWeight(float cosine,float relativeDepth){
    if(!(cosine>.025f && relativeDepth>.05f))return 0.f;
    return fminf(4.f,cosine/relativeDepth);
}
// Camera weights are invariant to the order of the two contestants.
PAIR_FN float shared(float a,float b,float errorA,float errorB){
    if(!(a>0 && b>0))return 0.f;
    float e=fminf(fabsf(errorA),fabsf(errorB))/.008f;
    return sqrtf(a*b)*(.2f+.8f/(1.f+e*e));
}
PAIR_FN float compatibility(float a,float b,float width){
    if(!(a>0 && b>0 && width>0))return 0.f;
    float e=2*(a-b)/((a+b)*width);
    return fmaxf(0.f,1.f-e*e);
}
struct Decision {
    float total=0,difference=0,maximum=0;
    PAIR_FN void add(float first,float second,float w){
        if(!(w>0 && first>0 && second>0))return;
        total+=w;difference+=w*(first-second);maximum+=w*fmaxf(first,second);
    }
    // Negative favors keeping the model. Zero means insufficient evidence.
    PAIR_FN int choose(float margin,float floor)const{
        if(!(total>.12f && maximum>total*floor))return 0;
        return difference>total*margin?1:difference<-total*margin?-1:0;
    }
};
}
#undef PAIR_FN
