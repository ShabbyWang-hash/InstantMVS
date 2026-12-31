// Local linearization of weighted, normalized correlation under a plane
// displacement. The Schur complement removes source offset and contrast.
#pragma once
#include "rig.cuh"
namespace idpe::adaptive::alignment {
struct Symmetric {
    float xx=0,yy=0,zz=0,xy=0,xz=0,yz=0;
    AD void outer(float3 a,float w){
        xx+=w*a.x*a.x;yy+=w*a.y*a.y;zz+=w*a.z*a.z;
        xy+=w*a.x*a.y;xz+=w*a.x*a.z;yz+=w*a.y*a.z;
    }
    AD void merge(const Symmetric& b,float k){
        xx+=k*b.xx;yy+=k*b.yy;zz+=k*b.zz;
        xy+=k*b.xy;xz+=k*b.xz;yz+=k*b.yz;
    }
    AD float trace()const{return xx+yy+zz;}
    AD bool solve(float3 rhs,float3& answer,float prior)const{
        // First eliminate depth (the first coordinate), then horizontal
        // and vertical slopes, stabilizing ill-conditioned local fits.
        float a=xx+prior;
        if(!(a>1.e-9f))return false;
        float b=xy/a,c=xz/a;
        float d=yy+prior-xy*b,e=yz-xz*b,f=zz+prior-xz*c;
        float t=rhs.y-b*rhs.x,u=rhs.z-c*rhs.x;
        if(!(d>1.e-9f))return false;
        u-=t*(e/d);f-=e*(e/d);
        if(!(f>1.e-9f))return false;
        float z=u/f,y=(t-e*z)/d;
        answer=vec(rhs.x/a-b*y-c*z,y,z);
        return true;
    }
};
struct Linear {
    Symmetric H{};
    float3 g{};
    AD void merge(const Linear& b,float k){
        H.merge(b.H,k);g=madd(b.g,k,g);
    }
    AD void observation(float3 a,float error,float weight){
        H.outer(a,weight);
        g=madd(a,error*weight,g);
    }
};
struct Correlation {
    float w=0,x=0,y=0,xx=0,xy=0,yy=0;
    float3 j{},jx{},jy{};
    Symmetric jj{};
    AD void add(float reference,float source,float3 grad,float mass) {
        w+=mass;x+=mass*reference;y+=mass*source;
        xx+=mass*reference*reference;xy+=mass*reference*source;yy+=mass*source*source;
        j=madd(grad,mass,j);
        jx=madd(grad,mass*reference,jx);
        jy=madd(grad,mass*source,jy);
        jj.outer(grad,mass);
    }
    AD float finish(Linear& result,float minVariance=.25f)const{
        if(!(w>.1f))return -2;
        float u=1.f/w;
        float a=xx-u*x*x,b=xy-u*x*y,c=yy-u*y*y;
        if(!(a>minVariance*w && c>minVariance*w))return -2;
        float inv=1.f/sqrtf(a*c);
        float3 dx=madd(j,-x*u,jx),dy=madd(j,-y*u,jy);
        float3 projected=madd(dy,-b/c,dx);
        result.g=scale3(projected,inv);
        // The Jacobian must also be orthogonal to the mean and gain.
        Symmetric h=jj;
        h.outer(j,-u);h.outer(dy,-1.f/c);
        result.H={};
        result.H.merge(h,1.f/c);
        return b*inv;
    }
};
}
