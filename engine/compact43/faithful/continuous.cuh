// Optional change to the fusion estimator. Evaluate the selected source
// tangent at the subpixel projection and project the surface back to the
// emitting camera. The identity setting retains the original arithmetic.
#pragma once
#include "common.h"
namespace idpe::surface {
__host__ __device__ inline float dot(float4 n,float3 v){
    return n.x*v.x+n.y*v.y+n.z*v.z;
}
__host__ __device__ inline float3 ray(float u,float v,const Camera& c){
    float x=(u-c.K[2])/c.K[0],y=(v-c.K[5])/c.K[4];
    return make_float3(c.R[0]*x+c.R[3]*y+c.R[6],c.R[1]*x+c.R[4]*y+c.R[7],
                       c.R[2]*x+c.R[5]*y+c.R[8]);
}
__host__ __device__ inline float3 offset(float3 a,const Camera& c){
    return make_float3(a.x-c.c[0],a.y-c.c[1],a.z-c.c[2]);
}
// Even when their normals agree, two tangents can intersect at an
// arbitrarily large distance on a grazing ray. Limit the displacement.
__host__ __device__ inline bool intersect(float4 tangent,const Camera& c,float x,float y,
                                          float u,float v,float& depth){
    float d=dot(tangent,ray(u,v,c));
    if(!(fabsf(d)>.045f))return false;
    float e=dot(tangent,ray(x,y,c))/d;
    if(!(fabsf(e-1.f)<.035f))return false;
    depth=tangent.w*e;
    return true;
}
struct Estimate {
    float num=0,den=1;
    __host__ __device__ void add(const Camera& ref,float3 X,float4 n,float3 Q){
        auto a=offset(X,ref);
        float distance=dot(n,a);
        if(!(distance*distance>.0025f*(a.x*a.x+a.y*a.y+a.z*a.z)))return;
        auto d=make_float3(Q.x-X.x,Q.y-X.y,Q.z-X.z);
        float change=dot(n,d)/distance;
        if(!(fabsf(change)<.010f))return;
        float w=1.f/(1.f+change*change*62500.f);
        num+=w*change;den+=w;
    }
    __host__ __device__ float depth(float ref,float amount)const{
        return ref*(1.f+amount*num/den);
    }
};
}
