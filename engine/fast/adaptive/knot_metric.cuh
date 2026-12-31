// Measure agreement of two inverse depths across a footprint with
// independent zero-mean x,y offsets of equal RMS in grid units.
#pragma once
#include "rig.cuh"
#include "../lattice/agreement.h"
namespace idpe::adaptive::knot_metric {
AD float cost(float4 a,float4 b,float sigma) {
    float dx=(a.y-b.y)*sigma,dy=(a.z-b.z)*sigma;
    float z=a.x-b.x;
    return fminf(.005f,sqrtf(z*z+dx*dx+dy*dy)/(a.x+b.x));
}
AD int choose(const lattice::Depth (&d)[4],const float4 (&p)[4],int mode){
    if(mode<=3)return lattice::select(d,mode);
    float scores[4]={};
    float sigma=mode==6?.70f:.35f;
    // Evaluate each distinct pair once. The input contains the transported
    // inverse depth and its slopes in the original knot frame.
    for(int i=0;i<4;i++) for(int j=i+1;j<4;j++){
        float v=d[i].z>0 && d[j].z>0?cost(p[i],p[j],sigma):.005f;
        scores[i]+=v;scores[j]+=v;
    }
    int best=-1;float score=1.e20f;
    for(int i=0;i<4;i++)if(d[i].z>0){
        float s=scores[i]+(mode==4?0.f:.0004f)*d[i].distance2;
        if(s<score){best=i;score=s;}
    }
    return best;
}
}
