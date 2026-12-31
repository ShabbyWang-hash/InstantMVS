// Forward transport: a camera with a good plane can propose it to a camera
// with an unrelated current depth. A reverse projection from the current
// hypothesis alone would never find this match.
#include "photos.cuh"
namespace idpe::adaptive {
namespace transfer {
using Word=unsigned long long;
GD Word pack(float score,int position) {
    return (Word(__float_as_uint(score))<<32)|unsigned(~position);
}
GD int position(Word a){return int(~unsigned(a));}
GD float strength(Word a){return __uint_as_float(unsigned(a>>32));}
__global__ void scatter(Geometry g,Tiles t,Field in,Settings s,PlanarColor src,Word* bins){
    Ray r=threadRay(g);
    if(!g.in(r.x,r.y))return;
    int id=r.id();
    auto tie=check(r,in,t,s);
    auto p=in.plane[id];
    float w=tie.strength;
    if(!tie.mask) {
        if(s.transfer<3 || in.quality[id]<128 || !(p.w<.35f))return;
        w=.22f;
    }
    if(w<.15f)return;
    auto X=r.lens().point(r.x,r.y,p.x);
    auto n=normal(r.lens().toWorld(r.x,r.y,p));
    auto c=src(g,r.ref,r.x,r.y);
    for(int slot=0;slot<r.lens().count;slot++){
        auto& link=r.node().link[slot];
        auto h=link.project(r.x,r.y,p.x);
        if(!g.contains(h))continue;
        auto& other=g.nodes[link.other].lens;
        if(!other.inside(p.x/h.z))continue;
        float angle=dot3(n,unit(minus3(other.center,X)));
        if(!(angle>.04f))continue;
        auto sample=pixel(h);
        int x=clipped(__float2int_rn(sample.x),g.w),y=clipped(__float2int_rn(sample.y),g.h);
        float diff=separation(c,src(g,link.other,x,y));
        if(diff>96.f)continue;
        float weight=clampf(w,.05f,2.5f)*clampf(2.5f*angle,.12f,1.f);
        weight*=__expf(-diff*.038f-1.6f*(sqr(sample.x-x)+sqr(sample.y-y)));
        if(tie.mask&(1u<<slot))weight*=1.16f;
        if(weight<.04f)continue;
        // Max of the pair (positive weight, inverse source index) gives
        // a deterministic tie-break independent of scheduling.
        atomicMax(bins+g.at(link.other,x,y),pack(weight,id));
    }
}
struct Score {float loss;unsigned views;};
GD Score rate(Ray r,Field in,Tiles t,float4 p,const Patch<5>& patch,Settings s) {
    Summary votes;
    float visible=0;
    for(int j=0;j<t.count;j++){
        int slot=t.at(r.ref,r.x,r.y,j);
        if(slot==255)break;
        const auto& link=r.node().link[slot];
        Warp warp(r,p,link);
        if(!warp.valid(r.g))continue;
        float cost=patch.score(r.g,link.other,warp);
        auto q=pixel(warp.h);
        int x=clipped(__float2int_rn(q.x),r.g.w),y=clipped(__float2int_rn(q.y),r.g.h);
        int k=r.g.at(link.other,x,y);
        float rho=move(in.plane[k],q.x-x,q.y-y).x;
        float delta=(rho*warp.h.z-p.x)/p.x;
        float error=link.roundtrip(r.x,r.y,warp.h,rho);
        float good=1.f/(1.f+sqr(1.5f*error)+sqr(180.f*delta));
        if(in.quality[k]>=128 && delta<-.016f)visible+=.10f;
        // A valid source supplies a vote even in a low-texture region. Its
        // projective agreement cannot lower the purely photometric cost.
        float loss=.75f*fminf(1.2f,cost)+.25f*(1.f-good);
        votes.add(loss,slot);
    }
    float score=votes.total(min(r.lens().count,t.count),s.visibility>0?s.visibility:.17f);
    return {score+fminf(.18f,visible),votes.views()};
}
GD float4 candidate(Ray r,Field in,int k){
    int a=k/r.g.n(),x=k%r.g.w,y=k/r.g.w%r.g.h;
    auto p=in.plane[k];
    for(int i=0;i<r.lens().count;i++){
        auto& l=r.node().link[i];
        if(l.other==a)return transport(l,p,x,y,r.x,r.y);
    }
    return face(0);
}
__global__ void gather(Geometry g,Tiles t,Field in,Field out,Settings s,const Word* bins) {
    Ray r=threadRay(g);
    if(!g.in(r.x,r.y))return;
    int id=r.id();
    float4 before=in.plane[id];int label=in.quality[id];
    auto view=in.views[id];
    out.set(id,before,view,label);
    if((label==123 && s.support)||(label==124 && s.hold))return;
    auto main=bins[id];
    Word nearby=0;float best=0;
    if(s.transfer>=2){
        float l=r.gray();
        #pragma unroll 1
        for(int i=0;i<16;i++){
            int k=i&7;
            int a=i<8?2:5;
            int x=r.x+a*((k==0||k==4)?0:k<4?1:-1);
            int y=r.y+a*((k==2||k==6)?0:(k<2||k==7)?1:-1);
            if(!g.in(x,y))continue;
            auto q=bins[g.at(r.ref,x,y)];
            if(!q || q==main)continue;
            float diff=fabsf(l-g.gray(r.ref,x,y));
            float w=strength(q)*__expf(-.04f*diff-.09f*a);
            if(w>best){best=w;nearby=q;}
        }
    }
    if(!(main||nearby))return;
    Patch<5> patch(r);
    auto ref=rate(r,in,t,before,patch,s);
    float low=ref.loss-.015f-.02f*(label>=128);
    #pragma unroll 1
    for(int j=0;j<2;j++){
        Word data=j?nearby:main;
        if(!data)continue;
        auto p=candidate(r,in,position(data));
        if(!legal(r,p))continue;
        auto q=rate(r,in,t,p,patch,s);
        float bias=s.transferScore*fminf(1.f,j?best:strength(data));
        if(q.loss-bias<low && q.views){
            low=q.loss-bias;
            p.w=q.loss;
            out.set(id,p,q.views,119);
        }
    }
}
}
void forwardTransfer(Geometry g,Tiles t,Field in,Field out,pictures::Pictures& images,Settings s,Runtime& time){
    Buffer<transfer::Word> bins(g.size());bins.fill();
    PlanarColor src{images.raw.get(),images.stride(),images.w,images.h};
    transfer::scatter<<<g.blocks(),dim3(32,4)>>>(g,t,in,s,src,bins.get());
    time.mark("forward",g.step);
    transfer::gather<<<g.blocks(),dim3(32,4)>>>(g,t,in,out,s,bins.get());
    time.mark("retest",g.step);
}
}
