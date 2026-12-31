// One ray through an arbitrary fitted surface is shared by all cameras.
// A displacement along the normal can be differentiated in the chart's
// two tangent directions since the viewing ray lies in the Jacobian nullspace.
#pragma once
#include "atlas.cuh"
#include "flow.h"
namespace idpe::adaptive::flow {
using atlas::Chart;
using atlas::Frame;
using atlas::side;
GD float3 project(const Lens& l,float3 x){
    auto m=l.world;
    float a=x.x*m[0]+x.y*m[1]+x.z*m[2];
    float b=x.x*m[3]+x.y*m[4]+x.z*m[5];
    float c=x.x*m[6]+x.y*m[7]+x.z*m[8];
    return vec(l.fx*a+l.cx*c,l.fy*b+l.cy*c,c);
}
GD float visibility(Geometry coarse,Field prior,int i,float3 h){
    float scale=1.f/float(1<<coarse.step);
    auto xy=pixel(h);
    float u=(xy.x+.5f)*scale-.5f,v=(xy.y+.5f)*scale-.5f;
    int x=clipped(__float2int_rn(u),coarse.w),y=clipped(__float2int_rn(v),coarse.h);
    int j=coarse.at(i,x,y);
    auto p=move(prior.plane[j],u-x,v-y);
    float e=p.x*h.z-1.f;
    bool strong=prior.quality[j]>=128 && p.w<.6f;
    if(strong && e>.03f)return 0;
    return .16f+.84f/(1.f+sqr(e*(strong?51.f:18.f)));
}
__global__ void estimate(Geometry native,Geometry coarse,Field prior,const Surface* planes,
                         const Frame* frames,const Chart* anchors,const Chart* in,
                         float4* results,Settings s,int iter){
    int id=blockIdx.x*blockDim.x+threadIdx.x;
    int k=id/atlas::cells,q=id%atlas::cells;
    auto original=anchors[id],local=in[id];
    auto plane=planes[k];
    results[id]={};
    bool expand=s.flow>=4;
    if(plane.center.w<=0 || (!expand && original.w<.025f))return;
    auto frame=frames[k];
    float3 n=normal(plane.form);
    float u=(q%atlas::side)-atlas::mid,v=(q/atlas::side)-atlas::mid;
    float3 X=madd(frame.u,u*frame.step,madd(frame.v,v*frame.step,madd(n,local.c*frame.step,frame.o)));
    float spacing=s.flowPitch*plane.stats.y/native.nodes[0].lens.fx;
    spacing=fmaxf(spacing,frame.step*.095f);
    spacing*=1.f/float(1<<iter);
    spacing=fmaxf(spacing,1.2f*plane.stats.y/native.nodes[0].lens.fx);
    Joint terms;
    for(int i=0;i<native.m;i++){
        auto& l=native.nodes[i].lens;
        auto d=minus3(X,l.center);
        float3 h=project(l,d);
        if(!native.contains(h) || !l.inside(1.f/h.z))continue;
        float den=dot3(d,n);
        float cosine=-den*rsqrtf(dot3(d,d));
        if(!(cosine>.06f))continue;
        float w=sqrtf(cosine)*fminf(1.f,plane.stats.y/h.z);
        if(s.flow>=2)w*=visibility(coarse,prior,i,h);
        if(w<.02f)continue;
        auto a=project(l,scale3(frame.u,spacing)),b=project(l,scale3(frame.v,spacing));
        float y[25];
        bool ok=true;
        #pragma unroll
        for(int z=0;z<25;z++){
            float3 pos=madd(a,float(z%5-2),madd(b,float(z/5-2),h));
            ok&=native.contains(pos);
            y[z]=native.grayAt(i,pos);
        }
        if(ok)terms.patch(y,-dot3(d,frame.u)/den,-dot3(d,frame.v)/den,spacing/den,w);
    }
    auto t=terms.finish();
    if(!(t.ncc>s.flowCut && t.curvature>.002f))return;
    float step=clampf(-t.gradient/(t.curvature+s.flowPrior),-.55f,.55f);
    float support=clampf((t.ncc-s.flowCut)*2,0.f,1.f)*(t.mass/(t.mass+.3f));
    float wt=support*t.curvature/(t.curvature+.12f);
    float goal=local.c+step*(spacing/frame.step);
    results[id]=make_float4(goal,wt,t.ncc,support);
}
__global__ void adjust(const Chart* anchors,const Chart* current,const float4* values,Chart* next,Settings s){
    int id=blockIdx.x*blockDim.x+threadIdx.x;
    int u=id%atlas::side,v=(id/atlas::side)%atlas::side;
    Chart prior=anchors[id],old=current[id];
    next[id]=old;
    if(prior.w<.025f && s.flow<4)return;
    auto center=values[id];
    int r=s.flow>=3?2:0;
    float amount=0,target=0;
    for(int j=-r;j<=r;j++){
        if(unsigned(v+j)>=atlas::side)continue;
        for(int i=-r;i<=r;i++){
            if(unsigned(u+i)>=atlas::side)continue;
            int k=id+j*atlas::side+i;
            auto obs=values[k];
            if(obs.y<=0)continue;
            float z=obs.x-current[k].a*i-current[k].b*j;
            float e=(z-old.c);
            float wt=obs.y/(1.f+.55f*(i*i+j*j)+42.f*e*e);
            amount+=wt;target+=z*wt;
        }
    }
    if(!(amount>1.e-4f))return;
    float data=amount/(amount+.075f*prior.w+.02f);
    float z=old.c+data*(target/amount-old.c);
    float cap=fminf(.85f,.05f+s.flowAmount*.5f);
    z=prior.c+clampf(z-prior.c,-cap,cap);
    if(!(fabsf(z)<1.5f))return;
    float confidence=old.w;
    if(s.flow>=4 && center.w>.12f)confidence=fmaxf(old.w,center.w*data);
    if(s.flow==5 && prior.w>.025f && center.w<.12f)confidence=prior.w*.7f;
    next[id]={old.a,old.b,z,confidence};
}
inline void improve(Geometry native,Geometry g,Field in,const Surface* planes,atlas::Storage& map,Settings s,Runtime& time){
    int size=atlas::cells*s.models;
    Buffer<float4> values(size);
    Buffer<Chart> x(size),y(size);
    const Chart* current=map.c.get();
    for(int it=0;it<s.flowRounds;it++){
        estimate<<<size/128,128>>>(native,g,in,planes,map.f.get(),map.c.get(),current,values.get(),s,it);
        adjust<<<size/128,128>>>(map.c.get(),current,values.get(),x.get(),s);
        std::swap(x,y);current=y.get();
    }
    std::swap(y,map.c);
    time.mark("chart_flow",g.step);
}
}
