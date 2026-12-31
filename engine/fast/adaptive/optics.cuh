#pragma once
#include "epipolar.h"
namespace idpe::adaptive::optical {
struct Coeff {
    float p[5]; // change of focal scale, two radial, two tangential terms
    AD float3 apply(float3 h)const{
        float x=h.x/h.z,y=h.y/h.z;
        float r=x*x+y*y;
        float f=p[0]+r*(p[1]+r*p[2]);
        float u=x*f+2*x*y*p[3]+(r+2*x*x)*p[4];
        float v=y*f+(r+2*y*y)*p[3]+2*x*y*p[4];
        return madd(vec(u,v,0),h.z,h);
    }
};
struct Gradient {
    float j[5];
    AD void add(float3 a,float3 h,float weight){
        float x=h.x/h.z,y=h.y/h.z;
        float r=x*x+y*y,g=(a.x*x+a.y*y)*weight;
        j[0]+=.0004f*g;
        j[1]+=.002f*g*r;
        j[2]+=.004f*g*r*r;
        j[3]+=.0003f*(2*x*y*a.x+(r+2*y*y)*a.y)*weight;
        j[4]+=.0003f*((r+2*x*x)*a.x+2*x*y*a.y)*weight;
    }
    AD float predict(const float* p)const{
        float value=0;
        for(int i=0;i<5;i++)value+=j[i]*p[i];
        return value;
    }
};
AD float3 local(const Lens& a,float3 dir){
    auto w=a.world;
    return vec(w[0]*dir.x+w[1]*dir.y+w[2]*dir.z,
               w[3]*dir.x+w[4]*dir.y+w[5]*dir.z,
               w[6]*dir.x+w[7]*dir.y+w[8]*dir.z);
}
// Differential of y^T [t] M x. x is the normalized reference ray,
// u=Mx, y the normalized source observation. Hold the pixel scale fixed,
// as in the pose-only estimate.
AD Gradient derive(const Lens& A,const Lens& B,float3 x,float3 u,float3 y,float3 t) {
    auto n=epi::cross(t,u);
    float d=sqrtf(sqr(n.x/B.fx)+sqr(n.y/B.fy));
    if(!(d>1e-11f))return {};
    auto v=epi::cross(y,t);
    auto a=local(A,B.rotate(v.x,v.y,v.z));
    Gradient result{};
    result.add(a,x,1.f/d);
    result.add(n,y,1.f/d);
    return result;
}
AD Coeff unscale(const float* q){
    return {{.0004f*q[0],.002f*q[1],.004f*q[2],.0003f*q[3],.0003f*q[4]}};
}
AD float2 adjust(const Lens& l,float2 p,const Coeff& model){
    auto h=epi::unpack(l,vec(p.x,p.y,1));
    float3 d=epi::pack(l,model.apply(h));
    return make_float2(d.x,d.y);
}
}
