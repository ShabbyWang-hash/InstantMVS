// Local height above a fitted 3D plane. Store only a bounded footprint.
// Coordinate and height units are the local cell pitch in world space.
#pragma once
#include <cmath>
#ifdef __CUDACC__
#define IDA __host__ __device__ __forceinline__
#else
#define IDA inline
#endif
namespace idpe::adaptive::atlas {
constexpr int side=160,cells=side*side;
constexpr float mid=.5f*(side-1);
using Wide=unsigned long long;
struct Cell {float x,y,z,w;};
struct Chart {float a,b,c,w;};
IDA float sat(float x){return fminf(1.f,fmaxf(0.f,x));}
IDA float sq(float x){return x*x;}
// Quantize individual contributions before reduction. Addition order then
// has no effect. Even 2^31 samples at weight 128 and |z|<=1.5 fit in u64.
struct Moment {
    Wide w,x,y,z,zz,views;
    // OR the index and its complement in separate halves. A bit present
    // in both halves proves two cameras disagree at that bit. This works
    // for every 32-bit index without modulo or a variable size bitset.
    IDA static Wide cameraBits(unsigned id){return (Wide(~id)<<32)|Wide(id);}
    IDA bool multiple()const{return unsigned(views)&unsigned(views>>32);}
    IDA static Moment contribution(float u,float v,float height,float weight,int camera){
        if(!(fabsf(u)<=.501f && fabsf(v)<=.501f && fabsf(height)<=1.5f && weight>0))return {};
        int q=int(floorf(height*2048+.5f));
        Wide k=1+int(127*sat(weight));
        return {k,k*Wide(int(floorf(u*2048+.5f))+2048),k*Wide(int(floorf(v*2048+.5f))+2048),
                k*Wide(q+4096),k*Wide(q*q),cameraBits(camera)};
    }
    IDA Cell read()const{
        if(!w)return {};
        float inv=1.f/float(w),scale=inv/2048;
        float height=z*scale-2.f;
        float scatter=fmaxf(0.f,zz*(inv/(2048.f*2048))-sq(height));
        float mass=float(w)/128.f;
        bool multi=multiple();
        float conf=(multi?1.f:.52f)*(mass/(mass+1.6f))/(1.f+56.f*scatter);
        return {x*scale-1.f,y*scale-1.f,height,conf};
    }
};
struct System {
    float w=0,x=0,y=0,z=0,xx=0,xy=0,yy=0,xz=0,yz=0;
    IDA void add(float u,float v,float e,float weight){
        w+=weight;x+=weight*u;y+=weight*v;z+=weight*e;
        xx+=weight*u*u;xy+=weight*u*v;yy+=weight*v*v;
        xz+=weight*u*e;yz+=weight*v*e;
    }
    IDA Chart solve(float prior)const{
        if(w<1e-4f)return {};
        float inv=1.f/w;
        float xx0=xx-x*x*inv+prior,xy0=xy-x*y*inv,yy0=yy-y*y*inv+prior;
        float det=xx0*yy0-xy0*xy0;
        float a=0,b=0;
        if(det>1.e-9f){
            float xu=xz-x*z*inv,yv=yz-y*z*inv;
            a=(xu*yy0-yv*xy0)/det;b=(yv*xx0-xu*xy0)/det;
        }
        float c=(z-a*x-b*y)*inv;
        float centered=1.f/(1.f+.38f*(x*x+y*y)*inv*inv);
        float conf=centered*w/(w+.57f);
        return {a,b,c,conf};
    }
};
IDA Chart fit(const Cell* data,int x,int y,float prior){
    Chart out{};
    for(int j=0;j<2;j++){
        System m;
        for(int v=-3;v<=3;v++){
            if(unsigned(y+v)>=side)continue;
            for(int u=-3;u<=3;u++){
                if(unsigned(x+u)>=side)continue;
                auto f=data[(y+v)*side+x+u];
                if(f.w<=0)continue;
                float a=u+f.x,b=v+f.y;
                float w=f.w/sq(1.f+.30f*(a*a+b*b));
                float delta=f.z-(out.a*a+out.b*b+out.c);
                if(j)w/=1.f+sq(delta*9.f);
                m.add(a,b,f.z,w);
            }
        }
        out=m.solve(prior);
    }
    if(!(fabsf(out.c)<1.5f && sq(out.a)+sq(out.b)<.25f))return {};
    return out;
}
// Evaluate each affine patch at the continuous query before blending.
// A depth ramp stays a ramp, including across a grid boundary.
IDA Chart sample(const Chart* data,float x,float y){
    if(!(x>=0 && x<side-1 && y>=0 && y<side-1))return {};
    int u=int(x),v=int(y);
    float a=0,b=0,c=0,sum=0;
    for(int t=0;t<4;t++){
        int i=u+(t&1),j=v+(t>>1);
        float dx=x-i,dy=y-j;
        Chart q=data[j*side+i];
        float w=(1.f-fabsf(dx))*(1.f-fabsf(dy))*q.w;
        a+=w*q.a;b+=w*q.b;c+=w*(q.c+q.a*dx+q.b*dy);sum+=w;
    }
    if(!(sum>1.e-6f))return {};
    return {a/sum,b/sum,c/sum,sum};
}
}
#undef IDA
