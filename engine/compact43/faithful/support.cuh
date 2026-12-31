// Support search keeps the original discrete samples, point order and RNG
// progression. Cache the strict upper triangle, not the 64 by 64 byte matrix.
#pragma once
template<int N>
struct EdgeMemo {
    unsigned table[(N*(N-1)/2+15)/16];
    __device__ __forceinline__ void reset(){
        #pragma unroll 4
        for(int i=0;i<(N*(N-1)/2+15)/16;i++) table[i]=0;
    }
    __device__ __forceinline__ bool blocked(int a,int b,const short2* points,const DataPassHelper* h) {
        int large=max(a,b),idx=large*(large-1)/2+min(a,b);
        int k=idx>>4,off=(idx&15)*2;
        unsigned prev=table[k],bits=(prev>>off)&3u;
        if(!bits) {
            bits=BresenhamLine(points[a],points[b],h)?1u:2u;
            table[k]=prev|(bits<<off);
        }
        return bits==1;
    }
    __device__ __forceinline__ bool any(int a,int b,int c,const short2* points,const DataPassHelper* h) {
        return blocked(a,b,points,h)||blocked(b,c,points,h)||blocked(c,a,points,h);
    }
};
struct LocalRandom {
    curandState *dst, state;
    __device__ __forceinline__ LocalRandom(curandState* p):dst(p),state(*p){}
    __device__ __forceinline__ ~LocalRandom(){*dst=state;}
};
__device__ __forceinline__ void leadingResiduals(float* values,int n) {
    // The reference reads only the 10th order statistic and values lower
    // than it. Keep its zero-padded small-set behavior.
    if(n<10) {sort_small(values,n);return;}
    float top[10];
    #pragma unroll
    for(int i=0;i<10;i++) top[i]=FLT_MAX;
    for(int i=0;i<n;i++) {
        float x=values[i];
        #pragma unroll
        for(int j=0;j<10;j++){
            float a=top[j];
            top[j]=fminf(a,x);
            x=fmaxf(a,x);
        }
    }
    #pragma unroll
    for(int j=0;j<10;j++) values[j]=top[j];
}
struct Supports {
    float d[8];
    short2 q[8];
    __device__ __forceinline__ void reset() {
        #pragma unroll
        for(int j=0;j<8;j++) { d[j]=FLT_MAX; q[j]=make_short2(-1,-1); }
    }
    __device__ __forceinline__ void add(short2 pt,float cost) {
        // Preserve the order of equal residuals. An incoming new minimum
        // displaces the entire suffix by one, even where that suffix has ties.
        bool shift=false;
        #pragma unroll
        for(int j=0;j<8;j++) {
            shift|=cost<d[j];
            float t=d[j]; short2 old=q[j];
            if(shift) { d[j]=cost; q[j]=pt;cost=t;pt=old; }
        }
    }
};
