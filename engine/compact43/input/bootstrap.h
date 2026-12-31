#pragma once
#include "pictures.cuh"
namespace idpe {
struct SeedPlan {
    int passes=0,first=0,rounds=3;
    bool linear=false,rows=false;
};
void bootstrap(const std::vector<View>&,const pictures::Pictures&,cudaTextureObject_t image,
            int width,int height,int shift,SeedPlan plan,int threads,unsigned seed,
            float4* result,unsigned* mask,uchar* quality);
}
