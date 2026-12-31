#pragma once
#include "tangent.cuh"
#include "conditioning.h"
namespace idpe::adaptive::conditioning {
// Evaluate the tangent Jacobian in camera coordinates. A rigid rotation
// leaves its two singular values unchanged. Perspective and unequal camera
// focal lengths are retained.
GD V<float> cameraVector(const Lens& l,float3 r){
    auto m=l.world;
    return {r.x*m[0]+r.y*m[1]+r.z*m[2],r.x*m[3]+r.y*m[4]+r.z*m[5],r.x*m[6]+r.y*m[7]+r.z*m[8]};
}
GD Footprint<float> projected(const Geometry& g,const Lens& lens,float3 x,float3 n){
    auto v=cameraVector(lens,minus3(x,lens.center));
    if(!(v.z>0.f))return {};
    float a=v.x/v.z,b=v.y/v.z;
    float x0=lens.fx*a+lens.cx,y0=lens.fy*b+lens.cy;
    if(!(x0>=0 && y0>=0 && x0<g.w && y0<g.h))return {};
    float fx=lens.fx/v.z,fy=lens.fy/v.z;
    return footprint<float>({fx,0,-a*fx},{0,fy,-b*fy},cameraVector(lens,n));
}
GD float secondRatio(Ray r,float4 p){
    auto x=r.lens().point(r.x,r.y,p.x);
    auto n=normal(r.lens().toWorld(r.x,r.y,p));
    float first=0,second=0;
    #pragma unroll 1
    for(int i=0;i<r.g.m;i++){
        float ratio=projected(r.g,r.g.nodes[i].lens,x,n).ratio();
        second=fmaxf(second,fminf(first,ratio));
        first=fmaxf(first,ratio);
    }
    return second;
}
}
