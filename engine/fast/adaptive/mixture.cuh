// A shared orientation can carry two plausible intercepts. Change only
// where the solver commits to an intercept, keeping its masks and labels.
#pragma once
#include "ncc.cuh"
namespace idpe::adaptive::mixture {
enum Rule : int {
    None=0, Local=1, Midpoint=2, Coin=3, Sixty=4, Block=5, Camera=6, Quartet=7,
    Child=8, Recheck=9, Source=10, Primary=11, Identity=12
};
struct Plan {
    int rule=None;
    unsigned salt=971;
    bool delayed() const { return rule>=Child; }
    void validate(const Settings& s,bool resolving,bool regions) const {
        if(rule==None)return;
        if(rule<0 || rule>Identity || resolving || regions || s.modelLevel!=2 || !s.models ||
           s.knots || s.imageFloor || s.readStep!=1 || s.support || s.witness || s.challenge ||
           s.rival || s.start<2 || s.partners || s.finish || s.lean>=0)
            throw std::runtime_error("mixture requires regular quarter models and standard promotion");
    }
};
// Draw one of six pairs in a 2x2 block. The quota applies before masking.
// Using a pair, instead of a checkerboard, avoids a preferred direction.
GD bool pairAt(int x,int y,int ref,Geometry g,unsigned salt){
    unsigned k=mix32(unsigned(g.at(ref,x&~1,y&~1))^salt);
    unsigned index=(x&1)+2*(y&1);
    unsigned mask=3u;
    switch(__umulhi(k,6u)){
        case 1: mask=5u;break;
        case 2: mask=6u;break;
        case 3: mask=9u;break;
        case 4: mask=10u;break;
        case 5: mask=12u;break;
        default:break;
    }
    return (mask>>index)&1u;
}
GD float4 change(float4 p,float rho){
    float t=rho/p.x;
    p.x=rho;p.y*=t;p.z*=t;
    return p;
}
GD bool take(Ray r,Plan plan){
    int cell=r.id();
    switch(plan.rule){
        case Local: case Midpoint:return true;
        case Quartet:return pairAt(r.x,r.y,r.ref,r.g,plan.salt);
        case Block:cell=r.g.at(r.ref,r.x&~15,r.y&~15);break;
        case Camera:return ((mix32(unsigned(r.ref>>1)^plan.salt)^r.ref)&1u)!=0;
        default:break;
    }
    unsigned k=mix32(unsigned(cell)^plan.salt);
    return k<(plan.rule==Sixty ? 0x9999999au : 0x80000000u);
}
__global__ static void assign(Geometry g,Field local,Field shared,Plan plan){
    Ray r=threadRay(g);
    if(!g.in(r.x,r.y))return;
    int id=r.id();
    if(shared.quality[id]!=124 || !take(r,plan))return;
    float4 p=shared.plane[id];
    float rho=local.plane[id].x;
    if(plan.rule==Midpoint)rho=.5f*(rho+p.x);
    shared.plane[id]=change(p,rho);
}
struct Alternatives {
    const float4* local=nullptr;
    Plan plan;
    GD float4 other(Field shared,int i) const {
        return change(shared.plane[i],local[i].x);
    }
    GD float4 verifier(Field shared,int i) const {
        if(plan.rule==Source && shared.quality[i]==124)return other(shared,i);
        return shared.plane[i];
    }
    GD float4 primary(Field shared,int i,Ray r) const {
        if((plan.rule==Primary || (plan.rule==Child && pairAt(r.x,r.y,r.ref,r.g,plan.salt)))
           && shared.quality[i]==124)return other(shared,i);
        return shared.plane[i];
    }
};
void promoteHalf(Geometry,Geometry,Field,Field,Settings,Alternatives);
}
