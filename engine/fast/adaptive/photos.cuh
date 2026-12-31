#pragma once
#include "tangent.cuh"
namespace idpe::adaptive {
struct PlanarColor {
    const uchar* source;
    size_t stride;
    int w,h;
    GD float3 operator()(Geometry g,int ref,int u,int v)const{
        pictures::Image a{source+stride*ref,w,h};
        int x=min(w-1,(2*u+1)*(1<<g.step)/2);
        int y=min(h-1,(2*v+1)*(1<<g.step)/2);
        return vec(g.gray(ref,u,v),float(a.chroma(x,y,0)),float(a.chroma(x,y,1)));
    }
};
GD float affinity(float3 a,float3 b,float3 width){
    auto d=minus3(a,b);
    return __expf(-.5f*(sqr(d.x/width.x)+sqr(d.y/width.y)+sqr(d.z/width.z)));
}
// Chroma differentiates walls of similar luminance. One unit in either
// chroma channel is a larger change in appearance than a unit of luma.
GD float separation(float3 a,float3 b) {
    auto d=minus3(a,b);
    return fabsf(d.x)+2.5f*(fabsf(d.y)+fabsf(d.z));
}
}
