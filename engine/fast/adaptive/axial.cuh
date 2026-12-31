// Estimate an orientation proposal density from all cameras together.
// Every event uses only the coarse stereo field and its geometric ties.
#pragma once
#include "axial.h"
#include "tangent.cuh"
namespace idpe::adaptive::axial {
__global__ void gather(Geometry g,Tiles t,Field f,Settings s,float4* data){
    int idx=threadIdx.x+blockIdx.x*blockDim.x;
    if(idx>=count)return;
    Random random(s.seed^mix32(idx+0xdd734e1au));
    float4 best{};
    for(int k=0;k<32;k++){
        int id=random.index(g.size());
        int a=id/g.w;
        Ray r{g,id%g.w,a%g.h,a/g.h};
        auto p=f.plane[id];
        if(!legal(r,p))continue;
        auto tie=check(r,f,t,s);
        if(!tie.mask)continue;
        float priority=(f.quality[id]>=128?1.f:.4f)*tie.strength;
        if(priority>best.w){
            best=r.lens().toWorld(r.x,r.y,p);
            best.w=priority;
        }
        if(best.w>.5f)break;
    }
    best.w=best.w>0?1.f:0.f;
    data[idx]=best;
}
GD float sum(float v){
    #pragma unroll
    for(int j=16;j;j>>=1)v+=__shfl_xor_sync(0xffffffffu,v,j);
    return v;
}
// Each warp follows one seed on the sphere. The sign of every observed
// normal can be flipped independently without changing the unoriented mode.
__global__ void fit(const float4* data,float4* table,int method){
    int j=blockIdx.x*blockDim.y+threadIdx.y;
    auto a=data[j];
    if(!a.w || !method){
        if(!threadIdx.x)table[j]=a;
        return;
    }
    float3 m=axis(a);
    for(int level=0;level<3;level++){
        float3 total={};
        #pragma unroll 4
        for(int i=threadIdx.x;i<count;i+=32){
            auto v=data[i];
            float z=dot3(m,axis(v));
            total=madd(axis(v),power(z,level)*z*v.w,total);
        }
        m=normalized(vec(sum(total.x),sum(total.y),sum(total.z)));
    }
    float weight=1;
    if(method==2){
        float valid=0,supportSum=0;
        #pragma unroll 4
        for(int i=threadIdx.x;i<count;i+=32){
            auto v=data[i];
            valid+=v.w;
            supportSum+=v.w*power(dot3(m,axis(v)),0);
        }
        weight=support(sum(supportSum),sum(valid));
    }
    if(!threadIdx.x)table[j]=make_float4(m.x,m.y,m.z,weight);
}
}
namespace idpe::adaptive {
void gatherNormals(Geometry g,Tiles t,Field f,Settings s,Runtime& time){
    auto buffer=s.orientationTable+axial::count;
    axial::gather<<<axial::count/128,128>>>(g,t,f,s,buffer);
    axial::fit<<<axial::count/4,dim3(32,4)>>>(buffer,s.orientationTable,s.normalShape);
    time.mark("normal_vote",g.step);
    if(s.profile){
        std::vector<float4> table(2*axial::count);
        CUDA(cudaMemcpy(table.data(),s.orientationTable,table.size()*sizeof(float4),cudaMemcpyDeviceToHost));
        double sum=0,valid=0;
        for(int i=0;i<axial::count;i++){
            sum+=table[i].w;
            valid+=table[i+axial::count].w;
        }
        std::cout<<"normal_vote level "<<g.step<<" valid "<<valid<<" mean_retention "<<sum/axial::count<<std::endl;
    }
}
}
