#pragma once
#include "optics.cuh"
namespace idpe::focus {
__global__ void reduce(Rig r,int l,int w,int h,cudaSurfaceObject_t dst){
    int x=blockIdx.x*32+threadIdx.x,y=blockIdx.y*8+threadIdx.y,j=blockIdx.z;
    if(x>=w || y>=h)return;
    float v=tex2DLayered<float>(r.level[l-1],2*x+1.f,2*y+1.f,j);
    if(l==1)v*=255;
    surf2DLayeredwrite(__half_as_ushort(__float2half(v)),dst,x*2,y,j);
}
struct Images {
    Rig r{};
    cudaArray_t arrays[5]{};
    cudaSurfaceObject_t output[5]{};
    Images(const pictures::Pictures& data,const Eye* eyes){
        r.w=data.w;r.h=data.h;r.m=data.n;r.eyes=eyes;
        for(int l=0;l<5;l++){
            int w=ceilDiv(r.w,1<<l),h=ceilDiv(r.h,1<<l);
            auto desc=l?cudaCreateChannelDesc(16,0,0,0,cudaChannelFormatKindFloat):cudaCreateChannelDesc<uchar>();
            auto shape=make_cudaExtent(w,h,r.m);
            CUDA(cudaMalloc3DArray(arrays+l,&desc,shape,cudaArrayLayered|cudaArraySurfaceLoadStore));
            cudaResourceDesc resource{};
            resource.resType=cudaResourceTypeArray;resource.res.array.array=arrays[l];
            cudaTextureDesc sampler{};
            sampler.filterMode=cudaFilterModeLinear;
            sampler.addressMode[0]=sampler.addressMode[1]=cudaAddressModeClamp;
            sampler.readMode=l?cudaReadModeElementType:cudaReadModeNormalizedFloat;
            CUDA(cudaCreateTextureObject(&r.level[l],&resource,&sampler,nullptr));
            if(l){
                CUDA(cudaCreateSurfaceObject(output+l,&resource));
                reduce<<<dim3(ceilDiv(w,32),ceilDiv(h,8),r.m),dim3(32,8)>>>(r,l,w,h,output[l]);
                CUDA(cudaGetLastError());
            }else{
                for(int i=0;i<r.m;i++){
                    cudaMemcpy3DParms p={};
                    p.srcPtr=make_cudaPitchedPtr(data.raw.get()+i*data.stride(),w,w,h);
                    p.dstArray=arrays[l];p.dstPos=make_cudaPos(0,0,i);
                    p.extent=make_cudaExtent(w,h,1);p.kind=cudaMemcpyDeviceToDevice;
                    CUDA(cudaMemcpy3DAsync(&p));
                }
            }
        }
    }
    Images(const Images&)=delete;
    ~Images(){
        for(int i=0;i<5;i++){
            if(output[i])cudaDestroySurfaceObject(output[i]);
            if(r.level[i])cudaDestroyTextureObject(r.level[i]);
            if(arrays[i])cudaFreeArray(arrays[i]);
        }
    }
};
}
