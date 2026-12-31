#pragma once
#include "ncc.cuh"
namespace idpe::adaptive {
AD float3 minus3(float3 a,float3 b){return vec(a.x-b.x,a.y-b.y,a.z-b.z);}
AD float3 cross3(float3 a,float3 b){return vec(a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x);}
AD float3 unit(float3 a){return scale3(a,1.f/sqrtf(fmaxf(dot3(a,a),1e-20f)));}
AD float3 normal(float4 a){return vec(a.x,a.y,a.z);}
AD float4 coeff(float3 n,float b){return make_float4(n.x,n.y,n.z,b);}
AD float3 upAxis(int major){
    return major==0?vec(1,0,0):major==1?vec(0,1,0):vec(0,0,1);
}
// A global support surface is proposed in world coordinates. Its normal
// points toward the cameras from which it was observed.
struct Surface {
    float4 form;
    float4 center;
    float4 stats;
    AD float dist(float3 x)const{return dot3(normal(form),x)-form.w;}
    AD float4 inverse(const Lens& c,float x,float y)const{
        float den=-dist(c.center);
        auto n=normal(form);
        float a=dot3(n,c.rotate(1.f/c.fx,0,0))/den;
        float b=dot3(n,c.rotate(0,1.f/c.fy,0))/den;
        float r=dot3(n,c.dir(x,y))/den;
        return make_float4(r,a,b,0.f);
    }
};
struct Hit {
    float4 position; // xyz in world, inverse camera depth
    float4 viewing;  // negative camera ray, confidence
    GD float distance(const Surface& plane)const{return plane.dist(normal(position))*position.w;}
    GD float support(const Surface& plane,float threshold)const{
        float e=distance(plane)/threshold;
        float dir=dot3(normal(plane.form),normal(viewing));
        return viewing.w*fmaxf(0.f,1.f-e*e)*clampf(dir*5.f,0.f,1.f);
    }
};
struct Measure {
    float rho,strength;
    unsigned mask;
    float error;
};
GD Measure check(Ray r,Field f,Tiles t,Settings s){
    int i=r.id();
    auto cur=f.plane[i];
    float sum=0,acc=0,errors=0;
    unsigned valid=0;
    float tolerance=clampf(.0006f+.62f/r.lens().fx,.0015f,.015f);
    for(int k=0;k<t.count;k++){
        int slot=t.at(r.ref,r.x,r.y,k);
        if(slot==255)break;
        const auto& link=r.node().link[slot];
        float3 h=link.project(r.x,r.y,cur.x);
        if(!r.g.contains(h))continue;
        auto q=pixel(h);
        int x=clipped(__float2int_rn(q.x),r.g.w),y=clipped(__float2int_rn(q.y),r.g.h);
        int j=r.g.at(link.other,x,y);
        auto src=f.plane[j];
        auto candidate=transport(link,src,x,y,r.x,r.y);
        if(!legal(r,candidate))continue;
        float d=candidate.x-cur.x;
        float error=fabsf(d)*link.sensitivity(h);
        float ratio=fabsf(d)/cur.x;
        if(!(error<1.8f*s.gate && ratio<3.f*tolerance*s.gate))continue;
        float w=1.f/(1.f+3.f*sqr(error/s.gate)+sqr(ratio/(s.gate*tolerance)));
        if(src.w>1.f)w*=.3f;
        if(w>.22f)valid|=1u<<slot;
        sum+=w;acc+=w*d;errors+=w*error;
    }
    float rho=cur.x+acc/(1.f+sum);
    float v=sum*clampf(1.2f-.75f*cur.w,.12f,1.f);
    if(f.quality[i]>=128)v*=1.25f;
    return {rho,v,valid,errors/(sum+.001f)};
}
GD float4 fitAxes(float3 u,float3 v,float3 h,float a,float b,float c) {
    float3 n=unit(madd(u,-a,madd(v,-b,h)));
    return coeff(n,dot3(n,h)*c);
}
struct Equations {
    float w=0,x=0,y=0,z=0,xx=0,xy=0,yy=0,xz=0,yz=0;
    AD void add(float a,float b,float c,float k) {
        w+=k;x+=k*a;y+=k*b;z+=k*c;
        xx+=k*a*a;xy+=k*a*b;yy+=k*b*b;xz+=k*a*c;yz+=k*b*c;
    }
    AD bool solve(float& a,float& b,float& c,float reg=1e-6f)const{
        if(w<=1e-5f)return false;
        float u=xx-x*x/w+reg,v=xy-x*y/w,s=yy-y*y/w+reg;
        float l=xz-x*z/w,t=yz-y*z/w,det=u*s-v*v;
        if(!(det>1e-10f))return false;
        a=(l*s-v*t)/det;
        b=(t*u-v*l)/det;
        c=(z-a*x-b*y)/w;
        return true;
    }
};
}
