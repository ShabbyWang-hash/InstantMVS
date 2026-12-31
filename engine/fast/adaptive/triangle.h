// A screen-space support triangle determines the extent of the center
// stencil. All lengths are measured on the active pyramid level.
#pragma once
#include <cmath>
#if defined(__CUDACC__)
#define TRIMATH __host__ __device__ __forceinline__
#else
#define TRIMATH inline
#endif
namespace idpe::adaptive::triangle {
struct Point { int x,y; };
TRIMATH int cross(Point a,Point b){return a.x*b.y-a.y*b.x;}
TRIMATH int length2(Point a){return a.x*a.x+a.y*a.y;}
TRIMATH int spacing(Point a,Point b,Point c,int boundary,bool limited){
    int area2=cross(a,b)+cross(b,c)+cross(c,a);
    if(area2<0)area2=-area2;
    int m=length2(a),v=length2(b),w=length2(c);
    m=m<v?m:v;m=m<w?m:w;
    // floor(sqrt(area)/2), then guard against a nearby support.
    int radius=int(sqrtf(.125f*area2));
    if(25*m<4*radius*radius)radius=int(sqrtf(float(m)));
    if(limited && boundary<radius)radius=boundary;
    int d=radius/5;
    return d>1?(limited?d:0):1;
}
TRIMATH float discrepancy(float predicted,float observed){
    // Absolute error in camera Z, using a difference of reciprocals
    // without subtracting two near-equal computed depths.
    return predicted>0 && observed>0 ? fabsf(observed-predicted)/(observed*predicted):1.e19f;
}
}
#undef TRIMATH
