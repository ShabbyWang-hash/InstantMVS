// Sample directions on the sphere. A slope box misses steep surfaces in
// perspective projection, even if the reference faces the center of a wall.
#pragma once
#include "tangent.cuh"
#include "axial.h"
namespace idpe::adaptive {
GD float3 sphere(Random& rnd){
    float h=rnd.signedValue(),st=sqrtf(fmaxf(0.f,1.f-h*h)),s,c;
    __sincosf(6.283185307f*rnd.value(),&s,&c);
    return vec(st*c,st*s,h);
}
GD float4 samplePlane(Ray r,float rho,Random& rnd,const Settings& s) {
    float3 n=sphere(rnd),noise=n;
    if(s.motionPrior>0){
        // An independent hash leaves the RNG stream for later proposals intact.
        float choice=float(mix32(rnd.state^0x7342d195u)>>8)*0x1p-24f;
        n=s.motion.draw(n,s.motionPrior,choice);
    }
    if(s.normalPrior>0 && s.orientationTable){
        auto index=mix32(rnd.state^0x580be349u)%axial::count;
        float choice=float(mix32(rnd.state^0x7b922d47u)>>8)*0x1p-24f;
        n=axial::draw(s.orientationTable[index],n,noise,s.normalPrior,s.normalJitter,choice);
    }
    if(s.orient>=2) {
        unsigned zone=rnd.next()%8;
        if(zone<=2)n=madd(n,(zone==2?.19f:0.f),s.up);
        else if(zone<=4)n=madd(s.up,-dot3(n,s.up),n);
        else if(zone==5)return face(rho);
    }
    auto p=oriented(r.lens(),r.x,r.y,rho,n);
    if(!legal(r,p))return perturb(face(rho),r.lens(),rnd,.9f);
    return p;
}
GD float4 spin(Ray r,float4 p,Random& rnd,float amount){
    auto v=r.lens().toWorld(r.x,r.y,p);
    float3 n=madd(sphere(rnd),amount,normal(v));
    auto q=oriented(r.lens(),r.x,r.y,p.x,n);
    return legal(r,q)?q:p;
}
}
