// Normal displacement by variable projection of per-view brightness and
// contrast. The same physical stencil is used in every source image.
#pragma once
#include <cmath>
#ifdef __CUDACC__
#define FLOW_INLINE __host__ __device__ __forceinline__
#else
#define FLOW_INLINE inline
#endif
namespace idpe::adaptive::flow {
constexpr int taps=9;
struct Step {float ncc,gradient,curvature,mass;};
struct Joint {
    float W=0,diagonal=0,energy=0,mixed=0,sum[taps]{},grad[taps]{};
    FLOW_INLINE void add(float (&f)[taps],float (&g)[taps],float w){
        float m=0,dm=0;
        #pragma unroll
        for(int i=0;i<taps;i++){m+=f[i];dm+=g[i];}
        m/=float(taps);dm/=float(taps);
        float norm=0,cross=0;
        #pragma unroll
        for(int i=0;i<taps;i++){
            f[i]-=m;g[i]-=dm;
            norm+=f[i]*f[i];cross+=f[i]*g[i];
        }
        if(!(norm>2 && w>0))return;
        float inverse=1.f/sqrtf(norm),ratio=cross/norm;
        w*=fminf(1.f,sqrtf(norm)/7.f);
        float eg=0,fg=0;
        #pragma unroll
        for(int i=0;i<taps;i++){
            float a=f[i]*inverse,b=(g[i]-ratio*f[i])*inverse;
            sum[i]+=w*a;grad[i]+=w*b;
            eg+=b*b;fg+=a*b;
        }
        W+=w;diagonal+=w*w;energy+=w*eg;mixed+=w*fg;
    }
    FLOW_INLINE void patch(const float (&image)[25],float a,float b,float inv,float weight){
        float f[taps],g[taps];
        #pragma unroll
        for(int k=0;k<taps;k++){
            int i=k%3-1,j=k/3-1,t=12+i+5*j;
            float dx=.5f*(image[t+1]-image[t-1]);
            float dy=.5f*(image[t+5]-image[t-5]);
            f[k]=image[t];g[k]=(a-i*inv)*dx+(b-j*inv)*dy;
        }
        add(f,g,weight);
    }
    FLOW_INLINE Step finish()const{
        float pairs=W*W-diagonal;
        if(!(pairs>.008f))return {-1,0,0,0};
        float corr=-diagonal,H=W*energy,g=W*mixed;
        #pragma unroll
        for(int i=0;i<taps;i++){
            corr+=sum[i]*sum[i];H-=grad[i]*grad[i];g-=grad[i]*sum[i];
        }
        return {fmaxf(-1.f,fminf(1.f,corr/pairs)),g/pairs,fmaxf(0.f,H/pairs),pairs};
    }
};
}
#undef FLOW_INLINE
