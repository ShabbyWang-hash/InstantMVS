#include "ncc.cuh"
#include "context.cuh"
#include "orientation.cuh"
#include "axial.cuh"
#include "refresh.h"
#include <iostream>
namespace idpe::adaptive {
template<int Width>
__global__ void startMap(Geometry g,Tiles t,Field out,Settings s) {
    Ray r=threadRay(g);
    if(!g.in(r.x,r.y))return;
    auto& a=r.lens();
    Random rng(r.id()^s.seed);
    ContextPatch<Width> patch(r,s);
    int peers=min(a.count,t.count);
    float phase=rng.value();
    Best best(face(.5f*(a.lo+a.hi),3),0);
    #pragma unroll 1
    for(int j=0;j<s.samples;j++){
        // Stratification staggers the candidates from adjacent pixels. Every
        // seed is available for immediate propagation in the next round.
        float rho=a.lo+(a.hi-a.lo)*(float(j)+phase)/s.samples;
        float4 p=face(rho);
        if(j&1)p=s.orient?samplePlane(r,rho,rng,s):perturb(p,a,rng,s.tilt);
        auto k=rankPlane(r,t,p,patch,{},0.f);
        best.offer(p,k.total(peers,s.visibility),k.views());
    }
    out.set(r.id(),best.p,best.mask,0);
}
GD int2 direction(int i){
    switch(i&7){
    case 0:return make_int2(-1,0);
    case 1:return make_int2(1,0);
    case 2:return make_int2(0,-1);
    case 3:return make_int2(0,1);
    case 4:return make_int2(-1,-1);
    case 5:return make_int2(1,1);
    case 6:return make_int2(-1,1);
    default:return make_int2(1,-1);
    }
}
GD int gather(Ray r,int k,Field in,float center,int iter) {
    int2 d=direction(k);
    bool far=(iter&1)==(k>=4);
    int dist=far?5:1;
    int best=r.id();
    float cost=100;
    #pragma unroll
    for(int j=0;j<4;j++){
        int x=r.x+d.x*dist,y=r.y+d.y*dist;
        dist+=(far?4:1);
        if(!r.g.in(x,y))break;
        float a=r.g.gray(r.ref,x,y);
        int id=r.g.at(r.ref,x,y);
        float c=in.plane[id].w+fminf(.4f,.006f*fabsf(a-center));
        if(c<cost){cost=c;best=id;}
    }
    return best;
}
template<int Width,bool Revisit=false>
__global__ void diffuse(Geometry g,Tiles t,Field in,Field out,Settings s,int iter,bool geometric,int stride=1){
    constexpr int K=10;
    Ray r=threadRay(g);
    if constexpr(Revisit){
        r.x=refresh::Axis(g.w,stride,r.ref,0).site(r.x);
        r.y=refresh::Axis(g.h,stride,r.ref,1).site(r.y);
    }
    if(!g.in(r.x,r.y))return;
    const Lens& cam=r.lens();
    int id=r.id();
    float center=r.gray();
    Random rng((id^s.seed)+unsigned(iter)*49271u);
    float4 proposals[K];
    unsigned near[4];
    auto current=proposals[0]=in.plane[id];
    #pragma unroll
    for(int k=0;k<8;k++){
        int i=gather(r,k,in,center,iter);
        int u=i%g.w,v=i/g.w-r.ref*g.h;
        proposals[k+1]=move(in.plane[i],r.x-u,r.y-v);
        if(k<4)near[k]=in.views[i];
    }
    unsigned mask=in.views[id];
    int anchor=randomSlot(mask,rng,t.at(r.ref,r.x,r.y,0));
    float step=pitch(r,anchor,current.x);
    auto cross=crossProposal(r,in,current.x,anchor);
    proposals[9]=(geometric && legal(r,cross))?cross:
        s.orient?samplePlane(r,current.x,rng,s):perturb(face(current.x),cam,rng,s.tilt);
    ContextPatch<Width> patch(r,s);
    // Accumulate one source at a time. A probability proportional to the
    // aggregate vote is the expected weighting of DPE's categorical draws.
    InlierLoss loss{s.visibility};
    float weights[8]={};
    float scores[K]={};
    unsigned keep[K]={};
    float sum=0;
    float factor=geometric?s.geometry:0;
    float threshold=.8f*__expf(-sqr(float(iter%10))/90.f);
    #pragma unroll 1
    for(int j=0;j<t.count;j++) {
        int slot=t.at(r.ref,r.x,r.y,j);
        if(slot==255)break;
        unsigned bit=1u<<slot;
        float costs[K];
        int good=0,bad=0;
        float likelihood=0;
        #pragma unroll
        for(int k=0;k<K;k++) {
            auto p=proposals[k];
            float c=legal(r,p)?photo(r,p,patch,slot,in,factor):2.f;
            costs[k]=c;
            if(c<.45f)keep[k]|=bit;
            if(c<threshold){likelihood+=__expf(-sqr(c)/.18f);good++;}
            if(c>1.2f)bad++;
        }
        int neighbors=0;
        #pragma unroll
        for(int k=0;k<4;k++)neighbors+=int(bool(near[k]&bit));
        float prior=.4f+.15f*neighbors+.2f*bool(mask&bit);
        float vote=good>2?likelihood/good:__expf(-sqr(threshold)/.18f);
        // In the mixture mode an isolated good match can be valid even
        // if most other proposals have no corresponding pixel in this view.
        float w=prior*((s.visibility>0?.045f:.003f)+(bad<4?vote:0.f));
        sum+=w;
        weights[j]=w;
        #pragma unroll
        for(int k=0;k<K;k++)scores[k]+=w*loss.encode(costs[k]);
    }
    float inv=1.f/fmaxf(sum,1e-8f);
    Best best(current,mask);best.p.w=3.f;
    #pragma unroll
    for(int k=0;k<K;k++) if(legal(r,proposals[k]))best.offer(proposals[k],loss.decode(scores[k]*inv),keep[k]);
    // Test one wide depth, one nearby disparity and one tilted surface.
    float4 init=best.p;
    for(int i=0;i<s.refine+2;i++) {
        auto p=best.p;
        if(i==0){
            p=face(cam.lo+(cam.hi-cam.lo)*rng.value());
            if(s.orient)p=samplePlane(r,p.x,rng,s);
        }
        else if(i==1){
            float length=max(.06f,s.tilt/(iter%10+1));
            if(!s.orient)p=perturb(p,cam,rng,length);
            else if(rng.next()&1)p=samplePlane(r,p.x,rng,s);
            else p=spin(r,p,rng,length*.42f);
        }
        else {
            p.x+=step*max(.25f,2.5f/(iter%10+1))*rng.signedValue();
            if(i&1)p=s.orient?spin(r,p,rng,.045f):perturb(p,cam,rng,.08f);
        }
        if(!legal(r,p))continue;
        float score=0,limit=loss.encode(best.p.w)*sum;
        unsigned views=0;
        for(int j=0;j<t.count;j++){
            int slot=t.at(r.ref,r.x,r.y,j);
            if(slot==255)break;
            float c=photo(r,p,patch,slot,in,factor);
            score+=loss.encode(c)*weights[j];
            if(c<.45f)views|=1u<<slot;
            if(score>=limit)break;
        }
        if(score<limit)best.offer(p,loss.decode(score*inv),views);
    }
    if(!isfinite(best.p.x))best.p=init;
    out.set(id,best.p,best.mask,in.quality[id]);
}
template<int Width>
__global__ void inspect(Geometry g,Tiles t,Field in,Field out,Settings s){
    Ray r=threadRay(g);
    if(!g.in(r.x,r.y))return;
    int i=r.id();
    auto p=in.plane[i];
    unsigned mask=in.views[i];
    if(!mask)mask=1u<<t.at(r.ref,r.x,r.y,0);
    unsigned use=0;
    float scale=0;
    int count=0;
    while(mask && count<4){
        int slot=__ffs(mask)-1;
        mask&=mask-1;
        use|=1u<<slot;
        scale+=r.disp(slot,p.x);
        count++;
    }
    float delta=fminf(.025f*p.x,count/fmaxf(1.f,scale));
    ContextPatch<Width> patch(r,s);
    float best=3,mid=3,outside=3,peakL=3,peakR=3;
    int loc=0;
    for(int j=-s.probeRadius;j<=s.probeRadius;j++){
        auto q=p;q.x+=delta*j;
        if(!legal(r,q))continue;
        float cost=0;
        for(unsigned a=use;a;a&=a-1)
            cost+=photo(r,q,patch,__ffs(a)-1,in,s.geometry*.5f);
        cost/=count;
        if(j==0)mid=cost;
        if(j==-1)peakL=cost;
        if(j== 1)peakR=cost;
        if(abs(j)>=2)outside=fminf(outside,cost);
        if(cost<best){best=cost;loc=j;}
    }
    // The nearest local minimum only counts if it is isolated from
    // secondary peaks. Keep both quality and the selected source bitset.
    float margin=outside-best;
    bool unique=s.visibility>0 && count==1 && best<.32f && margin>1.5f*s.confidence;
    bool strong=(unique || count>=min(2,r.lens().count)) && abs(loc)<=1 &&
                best<.48f && margin>s.confidence && patch.contrast*patch.sum>.20f;
    if(mid>best+.1f && loc && abs(loc)<=2)p.x+=delta*loc;
    else if(loc==0 && peakL+peakR-2*mid>.01f)
        p.x+=delta*clampf(.5f*(peakL-peakR)/(peakL+peakR-2*mid),-.5f,.5f);
    if(!legal(r,p))p=in.plane[i];
    p.w=best;
    int quality=strong?128+int(clampf(margin*140.f,0,127)):0;
    out.set(i,p,in.views[i],quality);
}
#include "refresh.inc"
#define CHOOSE_KERNEL(kernel,...) do { \
    if(s.patch==6)kernel<6><<<g.blocks(),dim3(32,4)>>>(__VA_ARGS__); \
    else if(s.patch==5)kernel<5><<<g.blocks(),dim3(32,4)>>>(__VA_ARGS__); \
    else kernel<3><<<g.blocks(),dim3(32,4)>>>(__VA_ARGS__); \
    CUDA(cudaGetLastError()); }while(0)
void initialize(const Geometry& g,Tiles t,Field out,Settings s){
    CHOOSE_KERNEL(startMap,g,t,out,s);
}
void propagate(const Geometry& g,Tiles t,Field in,Field out,Settings s,int n,bool geometry){
    CHOOSE_KERNEL(diffuse,g,t,in,out,s,n,geometry);
}
void classify(const Geometry& g,Tiles t,Field in,Field out,Settings s){
    CHOOSE_KERNEL(inspect,g,t,in,out,s);
}
}
