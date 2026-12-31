// Centers of independent full-search updates on the observation grid.
// Both the original dense and compact launch use the same ray's RNG seed.
#pragma once
#if defined(__CUDACC__)
#define REFRESH_HD __host__ __device__ __forceinline__
#else
#define REFRESH_HD inline
#endif
namespace idpe::adaptive::refresh {
struct Plan {
    int spacing=0;          // zero leaves the original propagation unchanged
    int dense=0;            // diagnostic, solve every ray then keep the same subset
    int broadcast=1;        // zero overwrites updated centers only
};
REFRESH_HD unsigned mix(unsigned x){
    x=(x^(x>>16))*0x7feb352du;
    x=(x^(x>>15))*0x846ca68bu;
    return x^(x>>16);
}
struct Axis {
    int size,step,start;
    REFRESH_HD Axis(int n,int s,int ref,int vertical):size(n),step(s){
        unsigned bits=mix(unsigned(ref)*0x9e3779b9u+0x915f26c1u);
        // Keep the first two bits for agreement with the parity experiment.
        unsigned phase=bits>>vertical;
        unsigned v=0;
        for(unsigned i=0;i<4;i++)v|=((phase>>(2*i))&1u)<<i;
        int length=n<s?n:s;
        start=int(v%unsigned(length));
    }
    REFRESH_HD int count()const{return 1+(size-1-start)/step;}
    REFRESH_HD int site(int i)const{return start+i*step;}
    REFRESH_HD int nearest(int x)const{
        int i=(x-start+step/2)/step;
        if(i<0)i=0;
        if(i>=count())i=count()-1;
        return site(i);
    }
};
}
#undef REFRESH_HD
