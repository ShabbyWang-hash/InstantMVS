#pragma once
#include <cmath>
#include <cstdint>
#ifdef __CUDACC__
#define HIST_ATTR __host__ __device__ __forceinline__
#else
#define HIST_ATTR inline
#endif
namespace idpe::adaptive::histogram {
constexpr int side=16,cells=side*side*side;
HIST_ATTR int limit(int x){return x<0?0:x>=side?side-1:x;}
HIST_ATTR int bin(float y,float cb,float cr){
    return limit(int(y/16)) + side*(limit(int(cb/5-17.6f)) + side*limit(int(cr/5-17.6f)));
}
HIST_ATTR unsigned long long signature(unsigned id){
    return static_cast<unsigned long long>(~id)<<32 | id;
}
HIST_ATTR bool distinct(unsigned long long v){
    return v && unsigned(v)!=~unsigned(v>>32);
}
// Frequencies are smoothed by a mass-preserving kernel over Y,Cb,Cr.
// A rare hue is useful only when its absolute evidence is also sufficient.
HIST_ATTR float support(float count,float total,float bg,float all,bool multiple,float prior){
    if(!(count>0 && total>0 && bg>0 && all>0))return 0.f;
    float ratio=(count*all)/(count*all+prior*(bg*total));
    float effective=count/(count+.25f);
    float population=total/(total+32.f);
    return ratio*effective*population*(multiple?1.f:.25f);
}
struct Cell {
    unsigned long long cameras;
    float mass;
};
HIST_ATTR Cell smooth(const Cell* input,int index,int stride){
    int pos=index/stride%side;
    auto a=input[index-(pos>0?stride:0)],b=input[index],c=input[index+(pos<side-1?stride:0)];
    return {a.cameras|b.cameras|c.cameras,.25f*(a.mass+2.f*b.mass+c.mass)};
}
}
#undef HIST_ATTR
