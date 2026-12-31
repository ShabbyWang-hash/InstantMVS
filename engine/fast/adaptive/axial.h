#pragma once
#include "rig.cuh"
namespace idpe::adaptive::axial {
constexpr int count=1024;
AD float power(float z,int i){
    float v=z*z;
    v*=v;v*=v;v*=v;v*=v;
    if(i>0)v*=v;
    if(i>1)v*=v;
    return v;
}
AD float3 axis(float4 v){return vec(v.x,v.y,v.z);}
AD float3 normalized(float3 a){
    return scale3(a,1.f/sqrtf(fmaxf(1.e-18f,dot3(a,a))));
}
// For a uniform unsigned direction, |n.v| is uniform in [0,1]. The
// following attenuation discounts broad, unsupported modes. The variance
// correction is a regularizer, not a hypothesis test at an adaptive mode.
AD float support(float sum,float valid){
    if(!(sum>0 && valid>=32))return 0.f;
    constexpr float mean=1.f/33.f,variance=1.f/65.f-mean*mean;
    float baseline=mean+3.f*sqrtf(variance/valid);
    return fmaxf(0.f,1.f-valid*baseline/sum);
}
AD float3 draw(float4 proto,float3 fallback,float3 noise,float probability,float jitter,float choice){
    if(!(choice<probability*proto.w))return fallback;
    return normalized(madd(noise,jitter,axis(proto)));
}
}
