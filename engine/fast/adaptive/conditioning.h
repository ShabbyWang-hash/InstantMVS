#pragma once
#include <cmath>
#ifdef __CUDACC__
#define COEFF_INLINE __host__ __device__ __forceinline__
#else
#define COEFF_INLINE inline
#endif
namespace idpe::adaptive::conditioning {
template<class T>struct V {
    T x,y,z;
    COEFF_INLINE T dot(V b)const{return x*b.x+y*b.y+z*b.z;}
    COEFF_INLINE V cross(V b)const{return {y*b.z-z*b.y,z*b.x-x*b.z,x*b.y-y*b.x};}
};
template<class T>struct Footprint {
    T area,high2;
    COEFF_INLINE T ratio() const{return high2>0?area/high2:0;}
    COEFF_INLINE T samples() const{return high2>0?area/sqrt(high2):0;}
};
// Compute the extreme singular values of the projection derivative in
// the surface tangent plane without choosing a basis. A convenient signed
// triple product also distinguishes the visible side.
template<class T>COEFF_INLINE Footprint<T> footprint(V<T> a,V<T> b,V<T> n) {
    T cross=n.dot(a.cross(b));
    if(!(cross<0))return {};
    T x=a.dot(n),y=b.dot(n);
    T aa=a.dot(a)-x*x,bb=b.dot(b)-y*y,ab=a.dot(b)-x*y;
    T hi=(aa+bb+sqrt((aa-bb)*(aa-bb)+4*ab*ab))*T(.5);
    return {-cross,hi};
}
template<class T>struct Fisher {
    T a=0,b=0,c=0,d=0,e=0,f=0;
    COEFF_INLINE void add(V<T> j){
        a+=j.x*j.x;b+=j.x*j.y;c+=j.x*j.z;
        d+=j.y*j.y;e+=j.y*j.z;f+=j.z*j.z;
    }
    // Normal displacement at unit pixel noise including the unknown
    // two tangent components. A singular design gets no finite bound.
    COEFF_INLINE T sigma(V<T> n)const{
        V<T> r={d*f-e*e,c*e-b*f,b*e-c*d};
        V<T> s={r.y,a*f-c*c,b*c-a*e};
        V<T> t={r.z,s.z,a*d-b*b};
        T det=a*r.x+b*r.y+c*r.z;
        T scale=a+d+f;
        T variance=n.x*r.dot(n)+n.y*s.dot(n)+n.z*t.dot(n);
        return det>T(1.e-12)*scale*scale*scale && variance>=0?sqrt(variance/det):T(1.e20);
    }
};
}
#undef COEFF_INLINE
