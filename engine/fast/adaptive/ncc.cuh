#pragma once
#include "model.cuh"
#include "inliers.cuh"
namespace idpe::adaptive {
// Affine inverse depth makes this a projective patch warp even for tilted
// planes. Hoist reference statistics out of the source and proposal loops.
struct Warp {
    float3 h,a,b;
    GD Warp(Ray r,float4 p,const Link& link) {
        h=link.project(r.x,r.y,p.x);
        a=madd(link.shift,p.y,link.u);
        b=madd(link.shift,p.z,link.v);
    }
    GD float3 at(float x,float y) const {return madd(a,x,madd(b,y,h));}
    GD bool valid(Geometry g) const {
        if(!g.contains(h))return false;
        auto u=pixel(h);
        float ax=a.x-u.x*a.z,ay=a.y-u.y*a.z;
        float bx=b.x-u.x*b.z,by=b.y-u.y*b.z;
        float det=ax*by-ay*bx;
        return det>.06f*h.z*h.z && det<16.f*h.z*h.z;
    }
};
template<int Width,bool Dilated=false> struct Patch {
    static constexpr int N=Width*Width;
    float ref[N],mass[N];
    float sum,contrast;
    GD static int loc(int k,int delta) {
        if constexpr (Width%2==0)return (2*k-(Width-1))*(Dilated?delta:1);
        else return (k-Width/2)*delta;
    }
    __device__ Patch()=default;
    GD Patch(Ray r,int spacing=1,float center=-1.f,float ox=0,float oy=0) {
        if(center<0)center=r.gray();
        float sum0=0,sum1=0,sum2=0;
        #pragma unroll
        for(int k=0;k<N;k++){
            int x=loc(k%Width,spacing),y=loc(k/Width,spacing);
            float d=r.g.gray(r.ref,r.x+ox+x*r.g.tapScale,r.y+oy+y*r.g.tapScale)-center;
            float w=__expf(-.02f*sqrtf(float(x*x+y*y))-fabsf(d)*(1.f/18));
            ref[k]=d;mass[k]=w;
            sum0+=w;sum1+=w*d;sum2+=w*d*d;
        }
        sum=1.f/fmaxf(1e-12f,sum0);
        float mu=sum1*sum;
        contrast=fmaxf(0.f,sum2-sum1*mu);
        float scale=rsqrtf(fmaxf(contrast,1e-12f));
        #pragma unroll
        for(int k=0;k<N;k++) ref[k]=(ref[k]-mu)*mass[k]*scale;
    }
    GD float score(Geometry g,int other,const Warp& warp,int spacing=1)const {
        if(!warp.valid(g)||contrast<1e-5f)return 2.f;
        // Centering both patches keeps covariance usable in low contrast
        // regions. Accumulating raw moments at 8-bit luma loses the small
        // residuals that drive the weak branch.
        float c=g.grayAt(other,warp.h);
        float s=0,ss=0,cov=0;
        #pragma unroll
        for(int k=0;k<N;k++){
            int x=loc(k%Width,spacing),y=loc(k/Width,spacing);
            float b=(Width%2 && k==N/2)?0.f:g.grayAt(other,warp.at(x*g.tapScale,y*g.tapScale))-c;
            s+=mass[k]*b;
            ss+=mass[k]*b*b;
            cov+=b*ref[k];
        }
        float var=ss-s*s*sum;
        return var>1e-5f?clampf(1.f-cov*rsqrtf(var),0.f,2.f):2.f;
    }
};
struct Best {
    float4 p;
    unsigned mask;
    GD Best(float4 init,unsigned views):p(init),mask(views){}
    GD void offer(float4 q,float c,unsigned valid) {
        if(c<p.w){q.w=c;p=q;mask=valid;}
    }
};
struct Summary {
    float a=2,b=2,c=2;
    unsigned mask=0;
    int count=0,first=-1;
    GD void add(float val,int slot){
        if(val<a){first=slot;}
        float v=fmaxf(val,a);a=fminf(a,val);
        c=fminf(c,fmaxf(v,b));b=fminf(b,v);
        if(val<.45f){mask|=1u<<slot;count++;}
    }
    GD float total(int n,float width=0) const {
        if(n<=1)return a;
        if(width>0)return InlierLoss{width}.top3(a,b,c,n);
        // Prefer a third confirming camera but bound the occlusion cost.
        return .42f*a+.42f*b+.16f*fminf(c,b+.4f)-.012f*fminf(5.f,float(count));
    }
    GD unsigned views() const {return mask?mask:(first>=0?1u<<first:0);}
};
template<class P> GD float photo(Ray r,float4 p,const P& patch,int slot,
                                  Field peer,float geometric,int spacing=1){
    const auto& link=r.node().link[slot];
    Warp warp(r,p,link);
    float cost=patch.score(r.g,link.other,warp,spacing);
    if(geometric>0 && cost<2)cost+=geometric*geom(r,peer,link,warp.h);
    return cost;
}
template<class P> GD Summary rankPlane(Ray r,Tiles t,float4 p,const P& patch,
                                       Field peer,float geometric,int spacing=1) {
    Summary k;
    for(int j=0;j<t.count;j++){
        int slot=t.at(r.ref,r.x,r.y,j);
        if(slot==255)break;
        k.add(photo(r,p,patch,slot,peer,geometric,spacing),slot);
    }
    return k;
}
GD float4 perturb(float4 p,const Lens& a,Random& random,float amount) {
    p.y+=p.x/a.fx*random.signedValue()*amount;
    p.z+=p.x/a.fy*random.signedValue()*amount;
    return p;
}
GD bool legal(Ray r,float4 p){
    return r.lens().inside(p.x) && (sqr(p.y*r.lens().fx)+sqr(p.z*r.lens().fy))<sqr(p.x*12.f);
}
GD float pitch(Ray r,int slot,float rho){
    return fminf(rho*.05f,1.f/fmaxf(1.f,r.disp(slot,rho)));
}
GD unsigned randomSlot(unsigned mask,Random& rng,int fallback){
    int n=__popc(mask);
    return n?atRank(mask,rng.index(n)):fallback;
}
}
