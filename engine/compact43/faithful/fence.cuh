// The reference uses a shortened two-ended walk on the coarsest edge map.
// Simulate the two ends together. Store exact answers for short segments
// indexed by their lower endpoint and signed displacement.
#pragma once
#include "common.h"
namespace idpe::fence {
constexpr int radius=12,span=2*radius+1,side=radius*span+radius+1;
constexpr int words=(side+31)/32;
struct Map {
    const uchar* edge;
    unsigned* lut;
    float sx,sy;
    int w,h,cap;
    __device__ __forceinline__ bool raw(short2 a,short2 b)const{
        int dx=abs(a.x-b.x),dy=abs(a.y-b.y);
        int mx=a.x<b.x?1:-1,my=(a.y<b.y?1:-1)*w;
        int nx=a.x>b.x?1:-1,ny=(a.y>b.y?1:-1)*w;
        int ia=a.x+w*a.y,ib=b.x+w*b.y;
        int err=max(dx,dy)/2,gx=0,gy=0;
        #pragma unroll 1
        for(int step=0;step<cap;step++) {
            // Tags are cleared before advancing, and the original still
            // reads one more sample. Equal coordinates use -1 at both ends.
            bool done=gx>=dx && gy>=dy;
            bool x=err>-dx,y=err<dy;
            gx+=x;gy+=y;
            err+=(y?dx:0)-(x?dy:0);
            ia+=(x?mx:0)+(y?my:0);
            ib+=(x?nx:0)+(y?ny:0);
            // Keep the released linear-index boundary rule.
            bool first=unsigned(ia)<unsigned(w*h) && edge[ia];
            bool last=unsigned(ib)<unsigned(w*h) && edge[ib];
            if(first || last)return true;
            if(done)break;
        }
        return false;
    }
    template<class P>
    __device__ __forceinline__ short2 get(P p,const DataPassHelper* d)const {
        if(d->edge_cuda[p.x+p.y*d->width])return make_short2(-1,-1);
        return make_short2(min(int(roundf(p.x*sx)),w-1),min(int(roundf(p.y*sy)),h-1));
    }
    __device__ __forceinline__ bool hit(short2 a,short2 b)const{
        if(a.x<0 || b.x<0)return false;
        int x=b.x-a.x,y=b.y-a.y;
        if(lut && abs(x)<=radius && abs(y)<=radius){
            int key=x+span*y;
            auto p=key<0?b:a;
            int k=abs(key);
            return (lut[(p.x+p.y*w)*words+(k>>5)]>>(k&31))&1u;
        }
        return raw(a,b);
    }
};
__global__ void precompute(Map m){
    int k=blockIdx.x*blockDim.y+threadIdx.y;
    if(k>=m.w*m.h*words)return;
    int i=k/words,j=(k%words)*32+threadIdx.x;
    auto a=make_short2(i%m.w,i/m.w);
    int y=(j+radius)/span,x=j-y*span;
    auto b=make_short2(a.x+x,a.y+y);
    bool valid=j<side && unsigned(b.x)<unsigned(m.w) && unsigned(b.y)<unsigned(m.h);
    bool ok=valid && m.raw(a,b);
    unsigned mask=__ballot_sync(~0u,ok);
    if(!threadIdx.x)m.lut[k]=mask;
}
inline Map create(const DataPassHelper& d,float4* scratch,int mode){
    int w=d.low_width,h=d.low_height;
    bool space=size_t(w)*h*words<=4ull*d.width*d.height;
    Map map{d.edge_low_res_cuda,mode>=2 && space?reinterpret_cast<unsigned*>(scratch):nullptr,
            float(w)/d.width,float(h)/d.height,w,h,
            std::max(1,int(std::round(std::max(w,h)/60.)))};
    if(map.lut)precompute<<<(w*h*words+7)/8,dim3(32,8)>>>(map);
    return map;
}
}
