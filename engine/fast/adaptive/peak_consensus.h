#pragma once
#include "rig.cuh"
// A displacement in one image does not have a fixed depth meaning.
// Express every observation in common inverse-depth units at the query.
// Pixel displacements below refer to the *source* image.
namespace idpe::adaptive::peak {
struct Landmark {
    float shift=0,weight=0;
};
// Five equally spaced samples of correlation. A monotone response, a
// plateau or two higher outside samples cannot determine a local maximum.
AD Landmark locate(float a,float b,float c,float d,float e){
    int k=b>c && b>=d?-1:d>c?1:0;
    float x=k<0?a:k==0?b:c;
    float y=k<0?b:k==0?c:d;
    float z=k<0?c:k==0?d:e;
    float h=2*y-x-z;
    if(!(y>.36f && y>fmaxf(a,e) && h>.025f && x>=-1.001f && z>=-1.001f))return {};
    float offset=.5f*(z-x)/h;
    float match=clampf((y-.36f)*2.f,0,1);
    float unique=clampf(6.f*(y-fmaxf(a,e)),0,1);
    float w=sqr(match)*unique*clampf(h*4.f,0,1);
    return {float(k)+clampf(offset,-.5f,.5f),w};
}
struct Consensus {
    float sum=0,precision=0,mass=0;
    int views=0;
    // u is displacement in units rho/f. j is the projected shift of
    // one such unit, in sample intervals. Minimize sum w*(j*u-shift)^2.
    AD void observe(Landmark p,float j,float geometry,float around=0.f){
        if(!(p.weight>0 && j>0 && geometry>0))return;
        float error=p.shift-around*j;
        float w=p.weight*geometry/(1.f+sqr(error*1.6f));
        sum+=w*p.shift*j;
        precision+=w*j*j;
        mass+=w;views++;
    }
    AD float estimate(float prior)const{
        return precision>1.e-10f?sum/(precision+prior):0.f;
    }
};
AD float affinity(float delta,float bound){
    float z=delta/bound;
    return fabsf(z)<3.f?1.f/(1.f+z*z):0.f;
}
}
