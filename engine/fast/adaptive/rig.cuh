// Inverse depth is affine over an arbitrary plane in a pinhole camera.
// Use the center value and two pixel derivatives. The fourth component is
// photometric cost when in a working map, world depth in the final Maps.
#pragma once
#include "scene.h"
#include <cmath>
#include <algorithm>
#include <array>
namespace idpe::adaptive {
#define AD __host__ __device__ __forceinline__
#define GD __device__ __forceinline__
AD float3 madd(float3 a,float b,float3 c) {
    return make_float3(a.x*b+c.x,a.y*b+c.y,a.z*b+c.z);
}
AD float3 vec(float a,float b,float c){return make_float3(a,b,c);}
AD float3 scale3(float3 a,float s){return vec(a.x*s,a.y*s,a.z*s);}
AD float dot3(float3 a,float3 b){return a.x*b.x+a.y*b.y+a.z*b.z;}
AD float2 pixel(float3 a){return make_float2(a.x/a.z,a.y/a.z);}
AD float sqr(float a){return a*a;}
AD float norm2(float2 a){return a.x*a.x+a.y*a.y;}
AD int up(int x,int y){return (x+y-1)/y;}
AD float clampf(float a,float low,float high){return fminf(high,fmaxf(low,a));}
AD float4 move(float4 q,float x,float y){
    q.x+=x*q.y+y*q.z;
    return q;
}
AD float4 face(float inv,float cost=2.f){return make_float4(inv,0,0,cost);}
struct Link {
    float3 u,v,origin,shift,back;
    int other;
    float base;
    float3 ru,rv,ro;
    // h is in homogeneous source coordinates scaled by reference inverse depth.
    AD float3 project(float x,float y,float rho)const{
        return madd(shift,rho,madd(v,y,madd(u,x,origin)));
    }
    AD float3 reverse(float sx,float sy,float srcRho)const {
        return madd(back,srcRho,madd(rv,sy,madd(ru,sx,ro)));
    }
    AD float roundtrip(float x,float y,float3 h,float srcRho) const {
        if(!(srcRho>0 && h.z>0))return 3.f;
        float2 q=pixel(h);
        float3 r=reverse(q.x,q.y,srcRho);
        return sqrtf(sqr(x-r.x/r.z)+sqr(y-r.y/r.z));
    }
    AD float sensitivity(float3 h) const {
        float2 p=pixel(h);
        float dx=shift.x-p.x*shift.z,dy=shift.y-p.y*shift.z;
        return sqrtf(dx*dx+dy*dy)/h.z;
    }
};
AD float4 transport(const Link& link,float4 p,int u,int v,int x,int y){
    // Solve rho_ref = pi_src^T (H_inf * pixel_ref + shift * rho_ref).
    float3 pi=vec(p.y,p.z,p.x-u*p.y-v*p.z);
    float a=1.f/(1.f-dot3(pi,link.shift));
    float du=dot3(pi,link.u)*a,dv=dot3(pi,link.v)*a;
    return make_float4(x*du+y*dv+dot3(pi,link.origin)*a,du,dv,p.w);
}
struct Lens {
    float fx,fy,cx,cy,lo,hi;
    int count;
    float world[9];
    float3 center;
    AD float3 rotate(float x,float y,float z) const {
        return vec(world[0]*x+world[3]*y+world[6]*z,
                   world[1]*x+world[4]*y+world[7]*z,
                   world[2]*x+world[5]*y+world[8]*z);
    }
    AD float3 dir(float x,float y)const{return rotate((x-cx)/fx,(y-cy)/fy,1.f);}
    AD float3 point(float x,float y,float rho)const{return madd(dir(x,y),1.f/rho,center);}

    AD bool inside(float rho) const {return rho>=lo && rho<=hi;}
    AD float4 toWorld(float x,float y,float4 p) const {
        float3 n=vec(-p.y*fx,-p.z*fy,-p.x+(x-cx)*p.y+(y-cy)*p.z);
        float inv=1.f/sqrtf(dot3(n,n));
        return make_float4((world[0]*n.x+world[3]*n.y+world[6]*n.z)*inv,
                           (world[1]*n.x+world[4]*n.y+world[7]*n.z)*inv,
                           (world[2]*n.x+world[5]*n.y+world[8]*n.z)*inv,1.f/p.x);
    }
};
// The scene normal becomes an inverse-depth gradient after dividing by its
// dot product with the current ray. Sign is immaterial for this chart.
AD float4 oriented(const Lens& l,float x,float y,float rho,float3 n) {
    float den=dot3(n,l.dir(x,y));
    if(!(fabsf(den)>1e-5f))return face(0);
    float z=rho/den;
    return make_float4(rho,z*dot3(n,l.rotate(1.f/l.fx,0,0)),
                      z*dot3(n,l.rotate(0,1.f/l.fy,0)),2.f);
}
struct Node {
    Lens lens;
    Link link[MAX_IMAGES-1];
};
struct Geometry {
    int w=0,h=0,m=0,step=0;
    const Node* nodes=nullptr;
    cudaTextureObject_t image=0;
    // Search units per grid sample, grid units per tap and image texels
    // per grid sample. The last only changes the information observed.
    float photoScale=1.f,tapScale=1.f,fetchScale=1.f;
    AD int n()const{return w*h;}
    AD int size()const{return m*w*h;}
    AD int at(int ref,int x,int y)const{return (ref*h+y)*w+x;}
    AD bool in(int x,int y)const{return unsigned(x)<unsigned(w) && unsigned(y)<unsigned(h);}
    AD bool contains(float3 a)const{
        return a.z>0 && a.x>=0 && a.y>=0 && a.x<w*a.z && a.y<h*a.z;
    }
#ifdef __CUDACC__
    GD float gray(int ref,float x,float y)const{return tex2DLayered<float>(image,(x+.5f)*fetchScale,(y+.5f)*fetchScale,ref);}
    GD float grayAt(int ref,float3 h)const{return gray(ref,h.x/h.z,h.y/h.z);}
#endif
    dim3 blocks(int x=32,int y=4)const{return dim3(up(w,x),up(h,y),m);}
};
inline Lens makeLens(const View& v,int s){
    const auto& c=v.cam;
    Lens l;
    l.fx=c.K[0]/s;l.fy=c.K[4]/s;
    l.cx=(c.K[2]+.5f)/s-.5f;l.cy=(c.K[5]+.5f)/s-.5f;
    l.lo=1.f/(c.depth_max*1.2f);l.hi=1.f/(c.depth_min*.6f);
    l.center=vec(c.c[0],c.c[1],c.c[2]);
    l.count=int(v.src.size());std::copy(c.R,c.R+9,l.world);
    return l;
}
inline Link makeLink(const Camera& a,const Camera& b,const Lens& A,const Lens& B,int j){
    double R[9]={},Ca[3]={},Cb[3]={};
    for(int i=0;i<3;i++) for(int k=0;k<3;k++){
        for(int t=0;t<3;t++) R[3*i+k]+=double(b.R[i*3+t])*a.R[k*3+t];
        Ca[i]-=double(a.R[3*k+i])*a.t[k];
        Cb[i]-=double(b.R[3*k+i])*b.t[k];
    }
    auto screen=[](Lens l,double x,double y,double z) {
        return vec(x*l.fx+z*l.cx,y*l.fy+z*l.cy,z);
    };
    auto translate=[&](const Camera& c,const double* from,Lens l){
        // The exported rotations are rounded decimals. Using -R^T*t
        // for the origin followed by the target's actual t avoids assuming
        // that R*R^T is exactly the identity in the target projection.
        double d[3]={c.t[0],c.t[1],c.t[2]};
        for(int k=0;k<3;k++)for(int t=0;t<3;t++) d[k]+=c.R[k*3+t]*from[t];
        return screen(l,d[0],d[1],d[2]);
    };
    auto rotate=[&](double x,double y,double z) {
        return screen(B,R[0]*x+R[1]*y+R[2]*z,
                        R[3]*x+R[4]*y+R[5]*z,
                        R[6]*x+R[7]*y+R[8]*z);
    };
    Link p;
    p.u=rotate(1./A.fx,0,0);p.v=rotate(0,1./A.fy,0);
    p.origin=rotate(-double(A.cx)/A.fx,-double(A.cy)/A.fy,1.);
    p.shift=translate(b,Ca,B);
    p.back=translate(a,Cb,A);
    auto back=[&](double x,double y,double z) {
        return screen(A,R[0]*x+R[3]*y+R[6]*z,
                        R[1]*x+R[4]*y+R[7]*z,
                        R[2]*x+R[5]*y+R[8]*z);
    };
    p.ru=back(1./B.fx,0,0);p.rv=back(0,1./B.fy,0);
    p.ro=back(-double(B.cx)/B.fx,-double(B.cy)/B.fy,1.);
    p.other=j;
    p.base=std::hypot(Ca[0]-Cb[0],Ca[1]-Cb[1],Ca[2]-Cb[2]);
    return p;
}
inline std::vector<Node> graph(const std::vector<View>& scene,int s) {
    std::vector<Node> out(scene.size());
    for(size_t i=0;i<scene.size();i++)out[i].lens=makeLens(scene[i],s);
    for(size_t i=0;i<scene.size();i++){
        auto& row=out[i];
        for(int j=0;j<row.lens.count;j++){
            int v=scene[i].src[j];
            row.link[j]=makeLink(scene[i].cam,scene[v].cam,row.lens,out[v].lens,v);
        }
    }
    return out;
}
}
