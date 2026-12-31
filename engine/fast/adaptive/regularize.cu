// Robust first-order smoothness in the inverse-depth chart. The local
// linear system predicts both directed depth differences plus a change of
// tangent. Stereo observations remain fixed during the relaxation.
#include "photos.cuh"
#include "affine.h"
namespace idpe::adaptive {
namespace regularizer {
struct alignas(16) Observation {
    float rho,weight;
    uchar4 shade;
    int pinned;
    GD float cost(Observation other)const{
        int y=abs(int(shade.x)-other.shade.x);
        int uv=abs(int(shade.y)-other.shade.y)+abs(int(shade.z)-other.shade.z);
        return .046f*y+.12f*uv;
    }
};
GD bool frozen(uchar q,Settings s){
    return (q==123 && s.support) || (q==124 && s.hold) || (q==118 && s.tileMode==3);
}
__global__ void constraints(Geometry g,Tiles t,Field in,PlanarColor photos,Settings s,
                            Observation* obs,float4* start){
    Ray r=threadRay(g);
    if(!g.in(r.x,r.y))return;
    int i=r.id();
    auto p=in.plane[i];
    auto m=check(r,in,t,s);
    auto color=photos(g,r.ref,r.x,r.y);
    uchar4 shade=make_uchar4(uchar(color.x+.5f),uchar(color.y+128.f),uchar(color.z+128.f),0);
    bool hold=frozen(in.quality[i],s);
    float quality=in.quality[i]>=128?1.f:.65f;
    float weight=m.mask?clampf(quality*m.strength,.025f,2.f):.015f;
    if(__popc(m.mask)>1)weight=fminf(2.f,1.3f*weight);
    if(!r.lens().inside(m.rho))m.rho=p.x;
    if(hold){weight=2.f;m.rho=p.x;}
    obs[i]={m.rho,weight,shade,int(hold)};
    p.x=m.rho;
    p.w=weight;
    start[i]=p;
}
GD int2 adjacent(int k){
    return make_int2(k<2?0:k%2?1:-1,k<2?(k==0?-1:1):k<4?0:(k<6?-1:1));
}
__global__ void smooth(Geometry g,const Observation* obs,const float4* current,
                       float4* next,Settings s,int stride,int phase){
    Ray r=threadRay(g);
    if(!g.in(r.x,r.y))return;
    int i=r.id();
    auto p=current[i];
    auto m=obs[i];
    next[i]=p;
    if(m.pinned)return;
    float height=p.x/r.lens().fx;
    float inv=1.f/height;
    float tol=s.relaxSigma*(1.f+.24f*(stride-1));
    float trust=m.weight;
    // A nearly unsupported seed may move to a strong, photometrically
    // similar region. The last kernel must check that proposal again.
    if(s.relaxMode>=3 && m.weight<.055f && p.w<.1f && phase<s.relaxBands){
        float best=.25f;
        float4 borrowed=p;
        #pragma unroll
        for(int k=0;k<8;k++){
            int2 d=adjacent(k);
            int x=r.x+d.x*stride,y=r.y+d.y*stride;
            if(!g.in(x,y))continue;
            int j=g.at(r.ref,x,y);
            auto b=current[j];
            float weight=b.w*__expf(-m.cost(obs[j]));
            if(weight>best){
                b=move(b,r.x-x,r.y-y);
                if(legal(r,b)){borrowed=b;best=weight;}
            }
        }
        p=borrowed;
        inv=r.lens().fx/p.x;height=1.f/inv;
    }
    System f;
    float error=(m.rho-p.x)*inv;
    float data=trust*s.relaxData/(1.f+sqr(error/(3.f*tol)));
    f.center(error,data);
    f.center(0.f,.04f+.17f*trust);
    float a0=p.y*stride*inv,b0=p.z*stride*inv;
    f.tangent(a0,b0,.028f+.045f*trust);
    float added=0,confidence=0;
    #pragma unroll 1
    for(int k=0;k<8;k++){
        int2 d=adjacent(k);
        int x=r.x+d.x*stride,y=r.y+d.y*stride;
        if(!g.in(x,y))continue;
        int j=g.at(r.ref,x,y);
        auto q=current[j];
        float z=(q.x-p.x)*inv;
        float a=q.y*stride*inv,b=q.z*stride*inv;
        float e=z-a0*d.x-b0*d.y;
        float h=z-a*d.x-b*d.y;
        // Keep high curvature possible while downweighting jumps across
        // occlusion boundaries and paths that cross an intensity edge.
        float ratio=(sqr(e)+sqr(h))*(.5f/sqr(tol));
        if(ratio>100.f)continue;
        float gap=m.cost(obs[j]);
        if(stride>1){
            int mid=g.at(r.ref,r.x+d.x*(stride/2),r.y+d.y*(stride/2));
            gap=fmaxf(gap,.75f*m.cost(obs[mid]));
        }
        float w=__expf(-gap)/(1.f+ratio);
        if(k>=4)w*=.7f;
        float mass=w*clampf(q.w+.05f,.06f,1.f);
        f.neighbor(float(d.x),float(d.y),z,a,b,mass,s.relaxNormal);
        added+=w;confidence+=w*q.w;
    }
    if(added<.2f)return;
    float a,b,c;
    if(!f.solve(a,b,c) || fabsf(c)>3.f*tol)return;
    float w=fmaxf(m.weight,.82f*confidence/(added+.35f));
    float4 updated=make_float4(p.x+height*c,a*height/stride,b*height/stride,w);
    if(legal(r,updated))next[i]=updated;
}
GD Summary rescore(Ray r,Tiles t,Field f,const Patch<5>& patch,float4 p,Settings s){
    return rankPlane(r,t,p,patch,f,fminf(.18f,s.geometry),1);
}
__global__ void checkFit(Geometry g,Tiles t,Field in,const float4* fit,Field out,Settings s){
    Ray r=threadRay(g);
    if(!g.in(r.x,r.y))return;
    int i=r.id(),q=in.quality[i];
    auto p=in.plane[i],candidate=fit[i];
    unsigned mask=in.views[i];
    out.set(i,p,mask,q);
    if(frozen(q,s) || candidate.w<.075f || !legal(r,candidate))return;
    float movement=fabsf(candidate.x-p.x)*r.lens().fx/p.x;
    bool remote=movement>3.f*s.relaxSigma;
    if(remote && (s.relaxMode<3 || q>=128))return;
    candidate.w=p.w;
    if(s.relaxMode>=2){
        Patch<5> patch(r);
        int m=min(t.count,r.lens().count);
        auto old=rescore(r,t,in,patch,p,s),now=rescore(r,t,in,patch,candidate,s);
        float before=old.total(m,s.visibility);
        float cost=now.total(m,s.visibility);
        if(remote && (cost+.04f>before || now.a>.45f || now.count<1))return;
        if(!remote && cost>before+(q>=128?.045f:.13f))return;
        if(now.mask)mask=now.mask;
        candidate.w=cost;
        if(remote)q=117;
    }
    out.set(i,candidate,mask,q);
}
}
void relax(Geometry g,Tiles t,Field in,Field out,pictures::Pictures& images,Settings s,Runtime& time){
    using namespace regularizer;
    Buffer<Observation> obs(g.size());
    Buffer<float4> scratch(g.size());
    auto source=PlanarColor{images.raw.get(),images.stride(),images.w,images.h};
    dim3 block(32,4);
    // An odd number of updates always finishes in scratch. checkFit then
    // writes the public field only after all its last neighbors are read.
    float4 *a=out.plane,*b=scratch.get();
    constraints<<<g.blocks(),block>>>(g,t,in,source,s,obs.get(),a);
    time.mark("constraints",g.step);
    int last=2*s.relaxBands-2;
    for(int it=0;it<=last;it++){
        int stride=1<<std::min(it,last-it);
        smooth<<<g.blocks(),block>>>(g,obs.get(),a,b,s,stride,it);
        std::swap(a,b);
    }
    time.mark("relax",g.step);
    checkFit<<<g.blocks(),block>>>(g,t,in,a,out,s);
    time.mark("validatefit",g.step);
}
}
