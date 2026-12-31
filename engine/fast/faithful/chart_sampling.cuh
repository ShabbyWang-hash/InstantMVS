// A geometric site, a photometric tap and a delivered pixel may live on
// different grids. Only image texture coordinates change here. Depth
// textures, neighbor addresses and geometry continue to use grid units.
#pragma once
namespace chart_sampling {
#ifdef IDPE_CHARTS
struct Units {float sx,sy,dx,dy,disparity,bx,by;};
static __device__ __constant__ Units units;
using Pos=float;
using Pair=float2;
__device__ __forceinline__ float tx(float u){return u*units.sx+units.bx;}
__device__ __forceinline__ float ty(float v){return v*units.sy+units.by;}
__device__ __forceinline__ float x(int c,int i){return c+i*units.dx;}
__device__ __forceinline__ float y(int c,int i){return c+i*units.dy;}
__device__ __forceinline__ Pair point(int2 p,int i,int j){return make_float2(x(p.x,i),y(p.y,j));}
__device__ __forceinline__ float focal(float f){return f*units.disparity;}
#else
using Pos=int;
using Pair=int2;
__device__ __forceinline__ float tx(float u){return u;}
__device__ __forceinline__ float ty(float v){return v;}
__device__ __forceinline__ int x(int c,int i){return c+i;}
__device__ __forceinline__ int y(int c,int i){return c+i;}
__device__ __forceinline__ Pair point(int2 p,int i,int j){return make_int2(p.x+i,p.y+j);}
__device__ __forceinline__ float focal(float f){return f;}
#endif
__device__ __forceinline__ float luma(cudaTextureObject_t image,float u,float v){
    return tex2D<float>(image,tx(u),ty(v));
}
}
