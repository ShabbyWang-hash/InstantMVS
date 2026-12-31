// A broad second receptive field for low local contrast. Preserve the full
// projective warp at each scale, even between different pixel center grids.
#pragma once
#include "ncc.cuh"
namespace idpe::adaptive {
GD Geometry coarse(Geometry g,cudaTextureObject_t image,int step) {
    g.w=up(g.w,1<<step);
    g.h=up(g.h,1<<step);
    g.image=image;
    return g;
}
template<int Width>
struct ContextPatch : Patch<Width> {
    float weight,scale;
    Geometry remote;
    Patch<4> evidence;
    GD static Patch<4> build(Ray r,Geometry g,float scale) {
        float x=(r.x+.5f)*scale-.5f,y=(r.y+.5f)*scale-.5f;
        Ray point{g,int(x),int(y),r.ref};
        return Patch<4>(point,1,g.gray(r.ref,x,y),x-point.x,y-point.y);
    }
    GD ContextPatch(Ray r,Settings s):
        Patch<Width>(r),
        weight(s.context*s.contrast*rsqrtf(s.contrast*s.contrast+this->contrast*this->sum)),
        scale(1.f/(1<<s.contextStep)),
        remote(coarse(r.g,s.overview,s.contextStep)),
        evidence(build(r,s.context>0?remote:r.g,s.context>0?scale:1.f)) {
        if(evidence.contrast<.0001f)weight=0;
        if(weight>0 && this->contrast<.0001f)weight=1;
    }
    GD float score(Geometry g,int other,const Warp& w,int spacing=1)const {
        float narrow=Patch<Width>::score(g,other,w,spacing);
        if(weight<=0.f || !w.valid(g))return narrow;
        Warp view=w;
        // Applying S H S^-1 leaves the first two columns' xy derivatives
        // with the translation from S. The z derivative gets the inverse
        // pixel stride. Apply each column separately to retain perspective.
        float offset=.5f*(scale-1.f);
        view.h.x=w.h.x*scale+offset*w.h.z;
        view.h.y=w.h.y*scale+offset*w.h.z;
        view.a.z=w.a.z/scale;
        view.b.z=w.b.z/scale;
        view.a.x=w.a.x+offset*view.a.z;
        view.a.y=w.a.y+offset*view.a.z;
        view.b.x=w.b.x+offset*view.b.z;
        view.b.y=w.b.y+offset*view.b.z;
        float wide=evidence.score(remote,other,view);
        return narrow+(wide-narrow)*weight;
    }
};
}
