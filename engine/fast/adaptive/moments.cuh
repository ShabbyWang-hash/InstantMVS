#pragma once
#include <cuda_runtime.h>
#include <cuda_fp16.h>

// DPE-style bilateral ZNCC for one remote 3x3 support. Rows are 16
// different query intensities and columns are eight warped source patches.
// Subtract the center from each patch. It still contributes to the weight
// sum and reference contrast, but drops out of all three source moments.
// This leaves exactly K=8, without discarding a tap. Layout per PTX 9.7,
// "Matrix Fragments for mma.m16n8k8", f16 operands, f32 accumulation.
namespace idpe::adaptive::moments {
constexpr unsigned full=0xffffffffu;
constexpr float eps=1e-5f;
struct Weights {float2 w,k;float norm,var,midW,midK;};
struct A {Weights lo,hi;};
struct Stats {float4 m,s,c;};
#define IDM __forceinline__ __device__
IDM float sum(float v) {
    v+=__shfl_xor_sync(full,v,1);
    return v+__shfl_xor_sync(full,v,2);
}
IDM float weight(float x,float center,float distance){
    return __expf(-.02f*distance-fabsf(x-center)*(1.f/18.f));
}
IDM Weights prepare(float center,float2 raw,float mid,float2 distance) {
    float w0=weight(mid,center,0);
    float2 u=make_float2(weight(raw.x,center,distance.x),weight(raw.y,center,distance.y));
    float inv=1.f/(sum(u.x+u.y)+w0);
    float x=raw.x-mid,y=raw.y-mid;
    float mu=sum(u.x*x+u.y*y)*inv;
    x-=mu;y-=mu;
    // Explicitly centered variance avoids subtracting two almost equal
    // numbers when most of the mass is concentrated far from the center.
    float v=sum(u.x*x*x+u.y*y*y)+w0*mu*mu;
    float k=rsqrtf(fmaxf(v,eps));
    return {u,make_float2(u.x*x*k,u.y*y*k),inv,v,w0,-w0*mu*k};
}
IDM int tap(int k){return k+(k>=4);}
IDM int dx(int k,int step){return ((tap(k)%3)-1)*step;}
IDM int dy(int k,int step){return ((tap(k)/3)-1)*step;}
IDM float radius(int k,int step){return (tap(k)&1)?float(step):1.41421356237f*step;}
IDM A setup(float query0,float query1,float2 raw,float mid,int step){
    int j=(threadIdx.x&3)*2;
    float2 r=make_float2(radius(j,step),radius(j+1,step));
    return {prepare(query0,raw,mid,r),prepare(query1,raw,mid,r)};
}
IDM unsigned pack(float x,float y){
    __half2 h=__floats2half2_rn(x,y);
    return unsigned(__half_as_ushort(h.x))|(unsigned(__half_as_ushort(h.y))<<16);
}
IDM unsigned pack(float2 h){return pack(h.x,h.y);}
IDM float4 mma(unsigned a0,unsigned a1,unsigned b) {
    float4 d;
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%7,%7,%7};"
        : "=f"(d.x),"=f"(d.y),"=f"(d.z),"=f"(d.w)
        : "r"(a0),"r"(a1),"r"(b),"f"(0.f));
    return d;
}
IDM Stats halfDots(const A& a,float2 b){
    unsigned w0=pack(a.lo.w),w1=pack(a.hi.w);
    unsigned x=pack(b),xx=pack(b.x*b.x,b.y*b.y);
    return {mma(w0,w1,x),mma(w0,w1,xx),mma(pack(a.lo.k),pack(a.hi.k),x)};
}
IDM float2 pair(float2 f,int i){
    return make_float2(__shfl_sync(full,f.x,i),__shfl_sync(full,f.y,i));
}
IDM void dots(float& m,float& s,float& c,float2 w,float2 k,float2 b) {
    m+=w.x*b.x; m+=w.y*b.y;
    s+=w.x*b.x*b.x; s+=w.y*b.y*b.y;
    c+=k.x*b.x; c+=k.y*b.y;
}
// Scalar FP32 control with the same input and output fragments.
IDM Stats floatDots(const A& a,float2 b){
    int r=threadIdx.x&28,t=threadIdx.x&3;
    Stats d{};
    #pragma unroll
    for(int j=0;j<4;j++){
        float2 x=pair(b,t*8+j),y=pair(b,t*8+4+j);
        float2 w0=pair(a.lo.w,r+j),w1=pair(a.hi.w,r+j);
        float2 k0=pair(a.lo.k,r+j),k1=pair(a.hi.k,r+j);
        dots(d.m.x,d.s.x,d.c.x,w0,k0,x);dots(d.m.y,d.s.y,d.c.y,w0,k0,y);
        dots(d.m.z,d.s.z,d.c.z,w1,k1,x);dots(d.m.w,d.s.w,d.c.w,w1,k1,y);
    }
    return d;
}
// If the weighted sample energy is concentrated into almost a DC
// offset, even FP32 subtraction of raw moments can lose the entire
// variance. Re-center the source explicitly *including the omitted tap*.
IDM void refine(float& v,float& c,float mu,float2 w,float2 k,float2 b){
    float x=b.x-mu,y=b.y-mu;
    v+=w.x*x*x;v+=w.y*y*y;c+=k.x*x;c+=k.y*y;
}
IDM Stats stableDots(const A& a,float2 b){
    int r=threadIdx.x&28,t=threadIdx.x&3;
    auto m=floatDots(a,b).m;
    m.x*=a.lo.norm;m.y*=a.lo.norm;m.z*=a.hi.norm;m.w*=a.hi.norm;
    Stats d{};
    d.s=make_float4(a.lo.midW*m.x*m.x,a.lo.midW*m.y*m.y,a.hi.midW*m.z*m.z,a.hi.midW*m.w*m.w);
    d.c=make_float4(-a.lo.midK*m.x,-a.lo.midK*m.y,-a.hi.midK*m.z,-a.hi.midK*m.w);
    #pragma unroll
    for(int j=0;j<4;j++){
        float2 x=pair(b,t*8+j),y=pair(b,t*8+4+j);
        float2 w0=pair(a.lo.w,r+j),w1=pair(a.hi.w,r+j);
        float2 k0=pair(a.lo.k,r+j),k1=pair(a.hi.k,r+j);
        refine(d.s.x,d.c.x,m.x,w0,k0,x);refine(d.s.y,d.c.y,m.y,w0,k0,y);
        refine(d.s.z,d.c.z,m.z,w1,k1,x);refine(d.s.w,d.c.w,m.w,w1,k1,y);
    }
    return d;
}
IDM bool suspect(const Weights& a,float m,float s){
    return s-m*m*a.norm<fmaxf(.06f*s,4.f*eps) && s>0 && a.var>=eps;
}
IDM float cost(const Weights& a,float m,float s,float c){
    float v=s-m*m*a.norm;
    if(v<=eps||a.var<eps)return 2.f;
    return fminf(2.f,fmaxf(0.f,1.f-c*rsqrtf(v)));
}
IDM float4 score(const A& a,Stats d){
    return make_float4(cost(a.lo,d.m.x,d.s.x,d.c.x),cost(a.lo,d.m.y,d.s.y,d.c.y),
                       cost(a.hi,d.m.z,d.s.z,d.c.z),cost(a.hi,d.m.w,d.s.w,d.c.w));
}
template<int Mode>
IDM float4 product(const A& a,float2 b){
    if constexpr(Mode==1)return score(a,floatDots(a,b));
    else{
        Stats d=halfDots(a,b);
        if constexpr(Mode==3){
            // Recompute the whole warp on unstable raw second moments.
            // All 32 lanes must participate in the shuffles.
            bool issue=suspect(a.lo,d.m.x,d.s.x)||suspect(a.lo,d.m.y,d.s.y)||
                       suspect(a.hi,d.m.z,d.s.z)||suspect(a.hi,d.m.w,d.s.w);
            if(__any_sync(full,issue))d=stableDots(a,b);
        }
        return score(a,d);
    }
}
#undef IDM
}
