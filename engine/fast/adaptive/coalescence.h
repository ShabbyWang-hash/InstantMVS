// Common-center agreement and a least-squares fit of four child tangents.
// All derivatives are per pixel on the fixed parameter grid, at every depth.
#pragma once
#include <cmath>
#if defined(__CUDACC__)
#define IDPE_RATE __host__ __device__ __forceinline__
#else
#define IDPE_RATE inline
#endif
namespace idpe::adaptive::coalescence {
struct Plan {
    int depth=0;       // Additional dyadic levels above the initial grid.
    int start=0;       // First photograph to use the shared unknowns.
    int method=3;      // One joint normal fit, a medoid, or the better of both.
    int iterations=2;
    int views=4;
    float threshold=2;
    float spread=.35f;
    float radius=.38f;
    float step=.85f;
    int relief=0;      // 1 profile out, 2 retain, 3 retain after fixed fit.
    float prior=.06f;
    int subdivide=0;
    int strict=0;      // Geometry and texture controls on accepted updates.
};
struct Chart {
    float z,x,y;
    IDPE_RATE float eval(float u,float v)const{return z+x*u+y*v;}
    IDPE_RATE Chart translate(float u,float v)const{return {eval(u,v),x,y};}
};
IDPE_RATE float side(int i){return i?.5f:-.5f;}
IDPE_RATE float xoff(int k,float spacing){return side(k&1)*spacing;}
IDPE_RATE float yoff(int k,float spacing){return side(k&2)*spacing;}
// For a candidate z + a*x + b*y, penalize center error as well as
// gradient error integrated over a symmetric support of given RMS radius.
// Symmetry cancels all off-diagonal entries of the normal matrix.
IDPE_RATE Chart jointly(const Chart (&p)[4],float spacing,float rms){
    float z=0,x=0,y=0;
    float m=rms*rms;
    for(int k=0;k<4;k++){
        z+=p[k].z;
        x+=xoff(k,spacing)*p[k].z+m*p[k].x;
        y+=yoff(k,spacing)*p[k].z+m*p[k].y;
    }
    float inv=1.f/(spacing*spacing+4*m);
    return {z*.25f,x*inv,y*inv};
}
IDPE_RATE float residual(Chart a,Chart b,float x,float y,float rms) {
    float z=a.eval(x,y)-b.z,u=rms*(a.x-b.x),v=rms*(a.y-b.y);
    return z*z+u*u+v*v;
}
IDPE_RATE float cost(Chart a,const Chart (&p)[4],float spacing,float rms,float rate){
    float total=0;
    for(int k=0;k<4;k++){
        float e=residual(a,p[k],xoff(k,spacing),yoff(k,spacing),rms);
        total+=fminf(64.f,e*rate*rate);
    }
    return total;
}
struct Fitted {Chart p;float loss;};
IDPE_RATE Fitted merge(const Chart (&p)[4],float spacing,float rms,float rate,int mode){
    Chart fitted=jointly(p,spacing,rms);
    float loss=mode==2?1.e30f:cost(fitted,p,spacing,rms,rate);
    if(mode>=2){
        for(int i=0;i<4;i++){
            Chart q=p[i].translate(-xoff(i,spacing),-yoff(i,spacing));
            float c=cost(q,p,spacing,rms,rate);
            if(c<loss){loss=c;fitted=q;}
        }
    }
    return {fitted,loss};
}
IDPE_RATE bool legal(Chart a,float span,float fx,float fy,float lo,float hi){
    // An affine function attains its extrema at corners. Checking the
    // minimum also bounds normalized slope everywhere on the square.
    float change=span*(fabsf(a.x)+fabsf(a.y));
    float x=fx*a.x,y=fy*a.y,lower=a.z-change;
    return lower>=lo && a.z+change<=hi && x*x+y*y<144.f*lower*lower;
}
}
#undef IDPE_RATE
