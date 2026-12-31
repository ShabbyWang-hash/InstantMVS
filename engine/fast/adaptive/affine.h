// A local plane z=c+a*x+b*y. Coordinates are normalized to one stencil
// step, and depths are offsets from the current estimate in pixel units.
#pragma once
#ifdef __CUDACC__
#define IDPE_SOLVE_INLINE __host__ __device__ __forceinline__
#else
#define IDPE_SOLVE_INLINE inline
#endif
namespace idpe::adaptive::regularizer {
struct System {
    float cc=0,ca=0,cb=0,aa=0,ab=0,bb=0;
    float rc=0,ra=0,rb=0;
    IDPE_SOLVE_INLINE void center(float z,float w){cc+=w;rc+=w*z;}
    IDPE_SOLVE_INLINE void tangent(float a,float b,float w){aa+=w;bb+=w;ra+=w*a;rb+=w*b;}
    IDPE_SOLVE_INLINE void neighbor(float u,float v,float z,float a,float b,float w,float smooth){
        // Predict the neighbor from this ray, then this ray from the
        // neighbor. Both observations have the same inverse-depth units.
        cc+=2.f*w;ca+=w*u;cb+=w*v;
        aa+=w*u*u;ab+=w*u*v;bb+=w*v*v;
        rc+=w*(2.f*z-(a*u+b*v));
        ra+=w*u*z;rb+=w*v*z;
        tangent(a,b,smooth*w);
    }
    IDPE_SOLVE_INLINE bool solve(float& a,float& b,float& c)const{
        if(!(cc>0))return false;
        float x=ca/cc,y=cb/cc;
        float i=aa-x*ca,j=ab-x*cb,k=bb-y*cb;
        float u=ra-x*rc,v=rb-y*rc;
        float det=i*k-j*j;
        if(!(det>1.e-12f))return false;
        a=(u*k-v*j)/det;
        b=(v*i-u*j)/det;
        c=rc/cc-x*a-y*b;
        return true;
    }
};
}
#undef IDPE_SOLVE_INLINE
