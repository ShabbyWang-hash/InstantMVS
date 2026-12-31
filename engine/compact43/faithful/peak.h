#pragma once
#include <cmath>
// The public disparity window tests strict minima j=2..58 in order.
// Once both neighbors are known, a cheaper out-of-radius minimum can
// never be displaced by an allowed minimum if all allowed indices have
// already been tested. Equal costs prefer the earlier (left) index.
#ifdef __CUDACC__
#define IDP __forceinline__ __host__ __device__
#else
#define IDP inline
#endif
namespace idpe::peaks {
IDP bool low(const float* q,int j){
    return q[j]<q[j-1] && q[j]<q[j+1];
}
IDP bool displaces(const float* q,int j,float central){
    return low(q,j) && (q[j]<central || (j<30 && q[j]==central));
}
IDP bool viable(float cost,int index,int radius){
    return cost<=.5f && index>=30-radius && index<=30+radius;
}
IDP bool decide(const float* q,float central,int index){
    float v=0;
    int count=0;
    for(int j=2;j<=58;j++){
        if(j==index || !low(q,j))continue;
        if(q[j]<central || (j<index && q[j]==central))return false;
        float d=q[j]-central;
        v+=d*d;
        count++;
    }
    return count?sqrtf(v)/count>.2f:central<=.15f;
}
}
#undef IDP
