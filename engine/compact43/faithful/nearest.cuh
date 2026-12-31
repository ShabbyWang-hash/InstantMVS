// Exact nearest-strong query for the DPE square-ring traversal.
// A summed-area table replaces the release's radius -> x -> y loops.
// All rectangular counts fit into a signed 32-bit integer at DPE dimensions.
#pragma once
#include "common.h"
namespace idpe {
template<class T, bool Classify>
__global__ void rowPrefix(const T* src,int* dst,int width,int height) {
    int y=blockIdx.x*blockDim.y+threadIdx.y, lane=threadIdx.x;
    if(y>=height) return;
    int carry=0;
    for(int j=0;j<width;j+=32) {
        int x=j+lane;
        int val=0;
        if(x<width) val=Classify ? src[y*width+x]==STRONG : int(src[y*width+x]);
        #pragma unroll
        for(int off=1;off<32;off*=2) {
            int left=__shfl_up_sync(0xffffffff,val,off);
            if(lane>=off) val+=left;
        }
        val+=carry;
        if(x<width) dst[y*width+x]=val;
        carry=__shfl_sync(0xffffffff,val,31);
    }
}
__global__ void transpose32(const int* src,int* dst,int w,int h) {
    __shared__ int tile[32][33];
    int x=blockIdx.x*32+threadIdx.x,y=blockIdx.y*32+threadIdx.y;
    #pragma unroll
    for(int j=0;j<32;j+=8) if(x<w && y+j<h) tile[threadIdx.y+j][threadIdx.x]=src[(y+j)*w+x];
    __syncthreads();
    x=blockIdx.y*32+threadIdx.x; y=blockIdx.x*32+threadIdx.y;
    #pragma unroll
    for(int j=0;j<32;j+=8) if(x<h && y+j<w) dst[(y+j)*h+x]=tile[threadIdx.x][threadIdx.y+j];
}
__device__ __forceinline__ int rectangle(const int* sat,int w,int x0,int y0,int x1,int y1) {
    int hi=sat[y1*w+x1]-(x0>0?sat[y1*w+x0-1]:0);
    int lo=y0>0?sat[(y0-1)*w+x1]-(x0>0?sat[(y0-1)*w+x0-1]:0):0;
    return hi-lo;
}
__global__ void nearestStrong(const uchar* state,short2* nearest,const int* sat,int w,int h) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=w*h) return;
    nearest[i]=make_short2(-1,-1);
    if(state[i]!=WEAK) return;
    int x=i%w,y=i/w;
    // Find the first closed square containing a strong point (Chebyshev distance).
    int a=1,b=101;
    while(a<b) {
        int r=(a+b)>>1;
        if(rectangle(sat,w,max(0,x-r),max(0,y-r),min(w-1,x+r),min(h-1,y+r))) b=r;
        else a=r+1;
    }
    if(a==101) return;
    int x0=max(0,x-a),x1=min(w-1,x+a),y0=max(0,y-a),y1=min(h-1,y+a);
    // The release visits the smallest x first, then the smallest y for that x.
    // The interior is empty, so an inclusive rectangle query suffices.
    a=x0;b=x1;
    while(a<b) {
        int u=(a+b)>>1;
        if(rectangle(sat,w,x0,y0,u,y1)) b=u;
        else a=u+1;
    }
    int u=a;
    a=y0;b=y1;
    while(a<b) {
        int v=(a+b)>>1;
        if(rectangle(sat,w,u,y0,u,v)) b=v;
        else a=v+1;
    }
    nearest[i]=make_short2(u,a);
}
inline void nearestByIntegral(const uchar* state,short2* nearest,int* work,int w,int h) {
    int* tmp=work+w*h;
    dim3 block(32,8);
    rowPrefix<uchar,true><<<(h+7)/8,block>>>(state,work,w,h);
    transpose32<<<dim3((w+31)/32,(h+31)/32),block>>>(work,tmp,w,h);
    rowPrefix<int,false><<<(w+7)/8,block>>>(tmp,work,h,w);
    transpose32<<<dim3((h+31)/32,(w+31)/32),block>>>(work,tmp,h,w);
    nearestStrong<<<(w*h+255)/256,256>>>(state,nearest,tmp,w,h);
}
}
