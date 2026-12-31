// Resolve locally competing tangent depths without averaging surfaces.
// Pixel coordinates and squared distances refer to the reference image.
#pragma once
#include <cmath>
#if defined(__CUDACC__)
#define LATTICE_INLINE __host__ __device__ __forceinline__
#else
#define LATTICE_INLINE inline
#endif
namespace idpe::lattice {
struct Depth {
    float z;
    float distance2;
};
LATTICE_INLINE bool valid(float z){return z>0 && z<1.e20f;}
LATTICE_INLINE float disagreement(float a,float b){
    if(!(valid(a)&&valid(b)))return .005f;
    return fminf(.005f,fabsf(a-b)/(a+b));
}
LATTICE_INLINE int select(const Depth (&p)[4],int mode){
    float best=1.e30f;int at=-1;
    for(int i=0;i<4;i++){
        if(!valid(p[i].z))continue;
        float score=0;
        for(int j=0;j<4;j++)score+=disagreement(p[i].z,p[j].z);
        if(mode==1)score=p[i].distance2;
        if(mode==3)score+=.0004f*p[i].distance2;
        if(score<best){at=i;best=score;}
    }
    return at;
}
LATTICE_INLINE float transport(float z,float nx,float ny,float nz,
                              float x,float y,float u,float v){
    float den=nx*u+ny*v+nz;
    if(!(valid(z)&&fabsf(den)>.001f))return -1;
    return z*((nx*x+ny*y+nz)/den);
}
}
#undef LATTICE_INLINE
