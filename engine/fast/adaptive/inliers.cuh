#pragma once
#include "model.cuh"
namespace idpe::adaptive {
// Each source can be occluded. For tau > 0, estimate the loss of a
// mixture over the DPE source weights by a smooth minimum. The forward
// transform is nonnegative, so the refinement lower bound still holds.
struct InlierLoss {
    float width;
    GD float encode(float cost)const{
        return width>0?1.f-__expf(-fmaxf(0,cost)/width):cost;
    }
    GD float decode(float cost)const{
        return width>0?-width*__logf(fmaxf(1e-8f,1.f-cost)):cost;
    }
    GD float top3(float a,float b,float c,int n)const{
        float odds=1.f+__expf((a-b)/width);
        if(n>2)odds+=__expf((a-c)/width);
        return a+width*__logf(min(3,n)/odds);
    }
};
}
