// Use a lower supporting surface only if the images and the estimated
// multi-camera geometry supply it. No axis, distance or plane is provided.
#include "photos.cuh"
#include "horizon.h"
#include "relief.cuh"
#include <iostream>
namespace idpe::adaptive {
namespace {
using horizon::Estimate;
using horizon::Basis;
using horizon::Sample;
__global__ void survey(Geometry g,Tiles t,Field in,Settings s,Basis b,PlanarColor images,int n,Sample* out){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    unsigned id=__umulhi(mix32(i^s.seed),unsigned(g.size()));
    int x=id%g.w,y=id/g.w%g.h,k=id/g.n();
    Ray r{g,x,y,k};
    out[i]={};
    float cos=-dot3(b.up,r.lens().dir(x,y));
    if(cos<.04f)return;
    auto m=check(r,in,t,s);
    if(!m.mask || m.strength<.18f)return;
    auto q=b.local(r.lens().point(x,y,m.rho));
    if(q.z<0)return;
    float3 c=images(g,k,x,y);
    float confidence=clampf(m.strength,.20f,1.6f);
    if(__popc(m.mask)<2)confidence*=.55f;
    // Prefer below-camera rays, but keep long baselines that constrain tilt.
    confidence*=clampf(2.f*cos,.25f,1.f);
    out[i]={coeff(q,confidence),coeff(c,0)};
}
GD float4 atSurface(const Estimate& model,const Lens& l,int x,int y) {
    float away=model.c-model.b.local(l.center).z;
    float3 p=model.b.local(l.center);
    away+=p.x*model.a+p.y*model.d;
    float3 axis=model.axis();
    float den=-1.f/fmaxf(away,1e-8f);
    return make_float4(dot3(axis,l.dir(x,y))*den,dot3(axis,l.rotate(1.f/l.fx,0,0))*den,
                       dot3(axis,l.rotate(0,1.f/l.fy,0))*den,0);
}
GD float tint(float3 c,const Estimate& model){
    auto m=model.mad;
    return affinity(c,model.tint,vec(clampf(2*m.x+24.f,26,64),
                                   clampf(2*m.y+5,6,15),clampf(2*m.z+5,6,15)));
}
__global__ void supportRays(Geometry g,Tiles t,Field in,Field out,Settings s,
                            PlanarColor images,Estimate model,terrain::State ground){
    Ray r=threadRay(g);
    if(!g.in(r.x,r.y))return;
    int i=r.id();
    float4 old=in.plane[i];
    int label=in.quality[i];
    unsigned original=in.views[i];
    out.set(i,old,original,label);
    if(ground.planes && !terrain::intersect(ground,model,r,old.x,s.gridWeight))return;
    float4 p=atSurface(model,r.lens(),r.x,r.y);
    if(!legal(r,p))return;
    float3 c=images(g,r.ref,r.x,r.y);
    float base=tint(c,model);
    float threshold=s.supportScore;
    if(base<threshold*.30f)return;
    float delta=(old.x-p.x)/p.x;
    if(delta>.012f && label>=128 && __popc(original)>=2 && old.w<.35f)return;
    auto m=check(r,in,t,s);
    // A reliable point in front of the candidate is an occluder.
    if(delta>.009f && m.mask && m.strength>.36f)return;
    float best=0,next=0;
    unsigned allowed=0;

    for(int k=0;k<t.count;k++){
        int slot=t.at(r.ref,r.x,r.y,k);
        if(slot==255)break;
        const auto& link=r.node().link[slot];
        auto h=link.project(r.x,r.y,p.x);
        if(!g.contains(h))continue;
        const Lens& other=g.nodes[link.other].lens;
        if(!other.inside(p.x/h.z))continue;
        float2 q=pixel(h);
        int x=clipped(__float2int_rn(q.x),g.w),y=clipped(__float2int_rn(q.y),g.h);
        int j=g.at(link.other,x,y);
        float4 a=in.plane[j];
        float d=(a.x*h.z-p.x)/p.x;
        if(d>.012f && in.quality[j]>=128 && a.w<.48f)continue;
        auto otherColor=images(g,link.other,x,y);
        float value=affinity(c,otherColor,vec(38,8,8))*sqrtf(base*tint(otherColor,model));
        if(fabsf(d)<.01f)value*=1.3f;
        if(value<threshold*.32f)continue;
        allowed|=1u<<slot;
        next=fmaxf(next,fminf(best,value));best=fmaxf(best,value);
    }
    if(__popc(allowed)<s.supportViews)return;
    float score=best+.4f*next;
    if(fabsf(delta)<.008f)score*=2.f;
    if(delta>.02f && m.strength>.22f)score*=.5f;
    if(!(score>=threshold))return;
    p.w=fminf(.25f,.04f/fmaxf(.1f,score));
    out.set(i,p,allowed,ground.planes && s.freeTerrain?122:123);
}
}
bool support(const std::vector<View>& scene,const Geometry& g,const Geometry& native,Tiles t,Field in,Field out,
             pictures::Pictures& images,Settings s,Runtime& time) {
    Basis b=Basis::from(scene);
    PlanarColor src{images.raw.get(),images.stride(),images.w,images.h};
    int n=std::min(131072,g.size());
    Buffer<Sample> buf(n);
    survey<<<up(n,128),128>>>(g,t,in,s,b,src,n,buf.get());
    std::vector<Sample> input(n);
    buf.read(input.data());
    auto model=horizon::estimate(b,input);
    if(s.profile)std::cout<<"support "<<model<<std::endl;
    time.mark("survey",g.step);
    if(!(model.c>0) || (!model.planar && s.support==1))return false;
    terrain::State field;
    terrain::Allocation space;
    if(s.support==4 || (s.support==3 && !model.planar))field=space.build(g,t,in,s,model,time);
    if(s.relief && field.planes)relief::refine(native,g,in,field,b,s,time);
    supportRays<<<g.blocks(),dim3(32,4)>>>(g,t,in,out,s,src,model,field);
    time.mark("support",g.step);
    return true;
}
}
