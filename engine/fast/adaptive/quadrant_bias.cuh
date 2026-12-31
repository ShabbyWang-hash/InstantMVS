// Reuse one set of image derivatives to jointly fit the carrier plane
// and independent, penalized, parallel displacements on four quadrants.
#pragma once
#include "differential.cuh"
#include "coalescence.h"
namespace idpe::adaptive::quadrant_bias {
using alignment::Symmetric;
using alignment::Linear;
using coalescence::Chart;
AD float3 product(const Symmetric& a,float3 x){
    return vec(a.xx*x.x+a.xy*x.y+a.xz*x.z,
               a.xy*x.x+a.yy*x.y+a.yz*x.z,
               a.xz*x.x+a.yz*x.y+a.zz*x.z);
}
// A change along the plane covector preserves the unit normal. The
// increments of the three variables are measured in displacement units
// at the center and at the horizontal and vertical half extents.
AD float3 parallel(Chart p,float span) {
    return vec(1.f,span*p.x/p.z,span*p.y/p.z);
}
struct Scalar {
    float3 cross;
    float rhs,recip;
    AD float optimum(float3 global)const {
        return (rhs-dot3(cross,global))*recip;
    }
    AD void eliminate(Linear& a)const {
        a.H.outer(cross,-recip);
        a.g=madd(cross,-rhs*recip,a.g);
    }
};
AD Scalar form(const Linear& a,float3 q,float lambda) {
    auto col=product(a.H,q);
    float h=dot3(q,col);
    return {col,dot3(a.g,q),h>1.e-8f?1.f/(lambda+h):0.f};
}
AD int quadrant(int group,int phase) {
    return (phase&1)?((group&1)*2+(group>>1)):group;
}
AD Chart scaled(Chart p,float factor){
    return {p.z*factor,p.x*factor,p.y*factor};
}
AD int slot(int x,int y,int span){
    return (2*x>=span)+2*(2*y>=span);
}
}
