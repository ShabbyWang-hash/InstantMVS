#pragma once
#include <cmath>
#ifdef __CUDACC__
#define OFFSET_FN __host__ __device__ __forceinline__
#else
#define OFFSET_FN inline
#endif
namespace idpe::adaptive::offset {
struct Best {
    double position,value;
    OFFSET_FN void offer(Best trial){
        if(trial.value>value || (trial.value==value && trial.position<position))*this=trial;
    }
};
// Contributions to sum_i w_i max(0,1-((x-p_i)/h_i)^2) in the open
// interval after an endpoint. All active intervals are concave there.
struct Polynomial {
    double a,b,c;
    OFFSET_FN Polynomial operator+(const Polynomial& p)const{return {a+p.a,b+p.b,c+p.c};}
    OFFSET_FN static Polynomial change(double p,double h,double w,bool entering){
        if(!(w>0 && h>0))return {0,0,0};
        if(!entering)w=-w;
        double q=w/(h*h);
        return {q,q*p,w-q*p*p};
    }
    OFFSET_FN Best stationary(double l,double r)const{
        // Any strict positive maximum must be stationary in an open
        // interval. At endpoints the derivative can only jump upward.
        if(!(a>0 && b>=a*l && b<=a*r && l<r))return {0,0};
        double x=b/a;
        return {x,c+x*b};
    }
    // Unused ties add zero-weight endpoints. A stationary point can then
    // lie exactly at an endpoint with no derivative jump. Different prefix
    // summations on either side can round B/A away from both intervals.
    // Evaluate the constrained maximum on the closed segment.
    OFFSET_FN Best maximum(double l,double r)const{
        if(!(a>0 && l<r))return {0,0};
        double x=fmin(r,fmax(l,b/a));
        return {x,c+x*(2*b-x*a)};
    }
};
}
#undef OFFSET_FN
