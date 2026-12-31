#pragma once
#include "optics.cuh"
#include "cloud.cuh"
#include <cub/device/device_scan.cuh>
namespace idpe::focus {
FD int span(int extent,int begin,int pitch,int step){
    return ceilDiv(min(pitch,extent-begin),step);
}
FD bool usable(const Eye& e,const Chart& a,int pitch){
    return a.p.x>0 && e.inside(a.p) && a.p.x>pitch*(fabsf(a.p.y)+fabsf(a.p.z));
}
__global__ void sizes(Rig rig,Grid grid,const Chart* charts,int stride,unsigned* count){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>grid.size())return;
    unsigned size=0;
    if(i<grid.size()&&usable(rig.eyes[grid.ref(i)],charts[i],grid.pitch)){
        int x=(i%grid.nx)*grid.pitch,y=(i/grid.nx%grid.ny)*grid.pitch;
        size=span(rig.w,x,grid.pitch,stride)*span(rig.h,y,grid.pitch,stride);
    }
    count[i]=size;
}
FD void coordinate(uchar* dst,float x){
    unsigned bits=__float_as_uint(x);
    #pragma unroll
    for(int i=0;i<4;i++)dst[i]=uchar(bits>>(8*i));
}
__global__ void emit(Rig rig,Grid grid,const Chart* charts,int stride,const unsigned* offsets,
                     const uchar* color,size_t bytes,uchar* output){
    int i=blockIdx.x*blockDim.y+threadIdx.y;
    if(i>=grid.size() || offsets[i]==offsets[i+1])return;
    int ref=grid.ref(i);
    pictures::Image image{color+bytes*ref,rig.w,rig.h};
    auto e=rig.eyes+ref;
    int x=(i%grid.nx)*grid.pitch,y=(i/grid.nx%grid.ny)*grid.pitch;
    int w=span(rig.w,x,grid.pitch,stride);
    auto a=charts[i];
    for(unsigned j=threadIdx.x;j<offsets[i+1]-offsets[i];j+=32){
        int u=x+(j%w)*stride,v=y+(j/w)*stride;
        float r=at(a.p,u-grid.x(i),v-grid.y(i));
        float3 p=e->world(u,v,r);
        auto c=image.bgr(u,v);
        auto dst=output+size_t(offsets[i]+j)*15;
        coordinate(dst,p.x);coordinate(dst+4,p.y);coordinate(dst+8,p.z);
        dst[12]=c.x;dst[13]=c.y;dst[14]=c.z;
    }
}
inline void write(const fs::path& path,Rig rig,Grid grid,const Chart* charts,const pictures::Pictures& images,Controls cfg,Clock& time){
    int n=grid.size();
    Buffer<unsigned> offsets(n+1);
    sizes<<<ceilDiv(n+1,128),128>>>(rig,grid,charts,cfg.stride,offsets.get());
    CUDA(cudaGetLastError());
    size_t bytes;
    CUDA(cub::DeviceScan::ExclusiveSum(nullptr,bytes,offsets.get(),offsets.get(),n+1));
    Buffer<uchar> storage(bytes);
    CUDA(cub::DeviceScan::ExclusiveSum(storage.get(),bytes,offsets.get(),offsets.get(),n+1));
    unsigned total;
    CUDA(cudaMemcpy(&total,offsets.get()+n,sizeof(total),cudaMemcpyDeviceToHost));
    if(!total)throw std::runtime_error("no supported focus patches");
    cloud::Segments cloud;
    auto dst=cloud.reserve(total);
    emit<<<ceilDiv(n,4),dim3(32,4)>>>(rig,grid,charts,cfg.stride,offsets.get(),images.raw.get(),images.stride(),dst);
    time.mark("emit");
    fs::create_directories(path/"DPE");
    cloud.write((path/"DPE/DPE.ply").string(),cfg.writer,cfg.threads);
    time.mark("write");
    std::cout<<"points "<<total<<std::endl;
}
}
