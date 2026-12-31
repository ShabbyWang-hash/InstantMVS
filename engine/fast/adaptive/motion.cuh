// The proposal acts on a uniform normal in the current world frame.
// Store symmetric maps so no sign or eigenvector choices reach the device.
#pragma once
#include "rig.cuh"
namespace idpe::adaptive {
struct AngularMap {
    float3 x,y,z;
    AD float3 act(float3 n)const{
        return vec(dot3(x,n),dot3(y,n),dot3(z,n));
    }
};
struct Motion {
    AngularMap along,across;
    AD float3 draw(float3 n,float probability,float sample)const{
        if(sample>=probability)return n;
        auto v=sample<.5f*probability?along.act(n):across.act(n);
        return scale3(v,1.f/sqrtf(fmaxf(dot3(v,v),1e-20f)));
    }
};
}
