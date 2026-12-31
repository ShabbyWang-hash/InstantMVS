#pragma once
#include "common.h"
namespace idpe {
// Float textures at every scale. Optionally store the integer-valued native
// luma in binary16, promoted to float for hardware interpolation. All input
// byte values have exact representations. Depth arrays always use binary32.
struct Texture {
    cudaArray_t data=nullptr;
    cudaTextureObject_t tex=0;
    int w=0,h=0,bytes=4;
    Texture()=default;
    Texture(const Texture&)=delete;
    ~Texture(){ if(tex) cudaDestroyTextureObject(tex); if(data) cudaFreeArray(data); }
    void create(int width,int height,bool half=false) {
        bytes=half?2:4;
        w=width;h=height;
        auto fmt=half?cudaCreateChannelDesc(16,0,0,0,cudaChannelFormatKindFloat):cudaCreateChannelDesc<float>();
        CUDA(cudaMallocArray(&data,&fmt,w,h));
        cudaResourceDesc res{};
        res.resType=cudaResourceTypeArray;
        res.res.array.array=data;
        cudaTextureDesc td{};
        td.addressMode[0]=td.addressMode[1]=cudaAddressModeClamp;
        td.filterMode=cudaFilterModeLinear;
        td.readMode=cudaReadModeElementType;
        CUDA(cudaCreateTextureObject(&tex,&res,&td,nullptr));
    }
    void set(const void* p,cudaMemcpyKind kind) {
        size_t pitch=size_t(w)*bytes;
        CUDA(cudaMemcpy2DToArray(data,0,0,p,pitch,pitch,h,kind));
    }
};
struct Layers {
    cudaArray_t data=nullptr;
    cudaTextureObject_t tex=0;
    ~Layers(){ if(tex) cudaDestroyTextureObject(tex); if(data) cudaFreeArray(data); }
    void create(int w,int h,int m,bool half=false,bool bytes=false) {
        auto fmt=bytes?cudaCreateChannelDesc<uchar>():half?cudaCreateChannelDesc(16,0,0,0,cudaChannelFormatKindFloat):cudaCreateChannelDesc<float>();
        CUDA(cudaMalloc3DArray(&data,&fmt,make_cudaExtent(w,h,m),cudaArrayLayered));
        cudaResourceDesc res{};
        res.resType=cudaResourceTypeArray;
        res.res.array.array=data;
        cudaTextureDesc td{};
        td.addressMode[0]=td.addressMode[1]=cudaAddressModeClamp;
        td.filterMode=cudaFilterModeLinear;
        td.readMode=bytes?cudaReadModeNormalizedFloat:cudaReadModeElementType;
        CUDA(cudaCreateTextureObject(&tex,&res,&td,nullptr));
    }
    void loadBytes(int i,int w,int h,const uchar* gray,size_t stride) {
        cudaMemcpy3DParms p{};
        p.srcPtr=make_cudaPitchedPtr(const_cast<uchar*>(gray),stride,w,h);
        p.dstArray=data; p.dstPos=make_cudaPos(0,0,i);
        p.extent=make_cudaExtent(w,h,1);
        p.kind=cudaMemcpyHostToDevice;
        CUDA(cudaMemcpy3D(&p));
    }
    void load(int i,const Texture& source) {
        cudaMemcpy3DParms p{};
        p.srcArray=source.data;
        p.dstArray=data; p.dstPos=make_cudaPos(0,0,i);
        p.extent=make_cudaExtent(source.w,source.h,1);
        p.kind=cudaMemcpyDeviceToDevice;
        CUDA(cudaMemcpy3D(&p));
    }
};
}
