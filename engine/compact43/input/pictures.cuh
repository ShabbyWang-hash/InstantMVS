#pragma once
#include "common.h"
// Device-resident luma and 4:2:0 chroma. Indices refer to pair.txt order.
namespace idpe::pictures {
struct Image {
    const unsigned char* y;
    int w,h;
#ifdef __CUDACC__
    __device__ __forceinline__ int chroma(int x,int y0,int component)const{
        // h2v2 fancy upsampling with edge expansion and horizontal bias.
        int cw=(w+1)>>1,ch=(h+1)>>1;
        int x1=x>>1,y1=y0>>1;
        int x2=min(cw-1,max(0,x1+2*(x&1)-1));
        int y2=min(ch-1,max(0,y1+2*(y0&1)-1));
        auto c=y+w*h+component*cw*ch;
        int u=3*c[y1*cw+x1]+c[y2*cw+x1];
        int v=3*c[y1*cw+x2]+c[y2*cw+x2];
        return ((3*u+v+8-(x&1))>>4)-128;
    }
    __device__ __forceinline__ static uchar clip(int val){return uchar(min(255,max(0,val)));}
    __device__ __forceinline__ uchar3 bgr(int x,int v) const {
        int l=y[v*w+x],b=chroma(x,v,0),r=chroma(x,v,1);
        return make_uchar3(clip(l+((116130*b+32768)>>16)),
                           clip(l+((-22554*b-46802*r+32768)>>16)),
                           clip(l+((91881*r+32768)>>16)));
    }
#endif
};
struct Pictures {
    int w=0,h=0,n=0;
    Buffer<uchar> raw;
    size_t stride()const {return size_t(w)*h+2ull*((w+1)/2)*((h+1)/2);}
    Image operator[](int i)const{return {raw.get()+stride()*i,w,h};}
    void color(int i,uchar3* bgr)const;
};
Pictures read(const std::vector<std::string>& files,int threads);
}
