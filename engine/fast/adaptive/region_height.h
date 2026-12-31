// Partition and order statistics shared between the CPU tests and device.
#pragma once
#include <cmath>
#if defined(__CUDACC__)
#define REGION_HD __host__ __device__ __forceinline__
#else
#define REGION_HD inline
#endif
namespace idpe::adaptive::height {
struct Plan {
    int mode=0;           // bit 0 moves the plane, bit 1 releases uncertain rays
    int bins=128,step=1;
    float tolerance=.003f;
};
using Word=unsigned long long;
constexpr Word empty=~Word(0);
constexpr int halfSide=1<<20;
constexpr float bound=.004f;
constexpr float tick=.016f/32767;
REGION_HD Word tile(int id,int u,int v){
    if(id<0 || id>=64 || u< -halfSide || v< -halfSide || u>=halfSide || v>=halfSide)return empty;
    return (Word(id)<<42)|(Word(u+halfSide)<<21)|Word(v+halfSide);
}
REGION_HD int code(float v){
    if(v>=.016f)return 65534;
    if(v<=-.016f)return 0;
    return int(floorf(v/tick+.5f))+32767;
}
REGION_HD Word record(Word group,float delta){
    return group==empty?empty:(group<<16)|Word(code(delta));
}
REGION_HD int select(const Word* sorted,int a){
    return int(sorted[a]&65535)-32767;
}
struct Quantile {
    int middle,span; // sum of both middle codes and interquartile distance
    REGION_HD bool seen()const{return span>=0;}
    REGION_HD float value()const{return fmaxf(-bound,fminf(bound,.5f*tick*middle));}
    REGION_HD bool unresolved(float distance,float tolerance)const{
        return float(span)*tick>2.f*tolerance*fabsf(distance);
    }
};
REGION_HD int lower(const Word* a,int begin,int stop,Word key){
    while(begin<stop){
        int mid=begin+(stop-begin)/2;
        if(a[mid]<key)begin=mid+1;else stop=mid;
    }
    return begin;
}
REGION_HD Quantile lookup(const Word* a,int count,Word group){
    if(group==empty)return {0,-1};
    int first=lower(a,0,count,group<<16);
    if(first==count || a[first]==empty || (a[first]>>16)!=group)return {0,-1};
    // Skip short runs with a local search. 65535 is reserved for the sentinel.
    Word end=(group<<16)|65535;
    int size=count-first;
    int step=1;
    while(step<size && a[first+step]<end)step=step>size/2?size:2*step;
    int stop=lower(a,first+step/2+1,first+step,end);
    int m=stop-first;
    int lo=first+(m-1)/2,hi=first+m/2;
    int q=(m-1)/4;
    return {select(a,lo)+select(a,hi),select(a,stop-1-q)-select(a,first+q)};
}
}
#undef REGION_HD
