#pragma once
#include "photos.cuh"
#include "atlas.cuh"
#include "histogram.cuh"
#include "envelope.cuh"
namespace idpe::adaptive {
struct Lattice {
    int w,h,m,k,step;
    int count()const{return w*h*m;}
    GD int tile(int v,int x,int y)const{return (v*h+y)*w+x;}
    GD int id(int plane,int v,int x,int y)const{return ((plane*m+v)*h+y)*w+x;}
    GD bool in(int x,int y)const{return unsigned(x)<unsigned(w) && unsigned(y)<unsigned(h);}
    GD Ray at(Geometry g,int v,int x,int y)const{
        return {g,min(g.w-1,x*step+step/2),min(g.h-1,y*step+step/2),v};
    }
    dim3 grid(int planes)const{return dim3(up(w,32),up(h,4),m*planes);}
};
struct Cues {
    float same=0,free=0;
    GD void vote(Measure d,float rho,float tol,float factor) {
        if(!d.mask || !(d.strength>.17f))return;
        float weight=factor*clampf(d.strength,0.f,1.f);
        float e=(d.rho-rho)/(rho*tol);
        if(fabsf(e)<1.f)same+=weight*(1.f-e*e);
        else if(e<-1.5f)free+=weight;
        // A confident closer point may hide the proposed surface. It gives
        // no evidence on a region that it does not see.
    }
};
template<bool color>
__global__ void gatherEvidence(Geometry g,Tiles t,Lattice grid,const Surface* planes,
                               const Measure* ties,__half2* votes,float* guidance,Settings s,PlanarColor source,histogram::Model hist,const envelope::Model* bounds) {
    int x=blockIdx.x*32+threadIdx.x,y=blockIdx.y*4+threadIdx.y;
    if(!grid.in(x,y))return;
    int plane=blockIdx.z/g.m,ref=blockIdx.z%g.m;
    auto r=grid.at(g,ref,x,y);
    float l=r.gray();
    if(!plane)guidance[grid.tile(ref,x,y)]=l;
    int id=grid.id(plane,ref,x,y);
    auto a=planes[plane];
    const Lens& lens=r.lens();
    float4 p=a.inverse(lens,r.x,r.y);
    if(a.center.w<=0 || a.dist(lens.center)<.02f*a.stats.y || !legal(r,p)){
        votes[id]=__floats2half2_rn(0,0);
        return;
    }
    auto X=lens.point(r.x,r.y,p.x);
    auto delta=minus3(X,normal(a.center));
    float distance=dot3(delta,delta)/sqr(a.center.w);
    if(distance>25.f){votes[id]=__floats2half2_rn(0,0);return;}
    float tol=fmaxf(1.25f*s.distance,1.f/lens.fx);
    Cues c;
    auto self=ties[r.id()];
    c.vote(self,p.x,tol,1.5f);
    float3 shade{};
    float best=0,second=0,aff=0,peak=0,runner=0;
    int count=0;
    if constexpr(color)shade=source(g,ref,r.x,r.y);
    for(int j=0;j<t.count;j++){
        int slot=t.at(ref,r.x,r.y,j);
        if(slot==255)break;
        auto& rel=r.node().link[slot];
        auto h=rel.project(r.x,r.y,p.x);
        if(!g.contains(h))continue;
        auto q=pixel(h);
        int u=clipped(__float2int_rn(q.x),g.w),v=clipped(__float2int_rn(q.y),g.h);
        int k=g.at(rel.other,u,v);
        auto match=ties[k];
        float rho=p.x/h.z;
        c.vote(match,rho,tol,1.f);
        if constexpr(color) {
            if(!g.nodes[rel.other].lens.inside(rho))continue;
            // A foreground occluder can have unrelated color. Treat the ray
            // as unobserved in that camera instead of penalizing the plane.
            if(match.mask && match.strength>.27f && match.rho>rho*(1.f+2.f*tol))continue;
            auto other=source(g,rel.other,u,v);
            float score=affinity(shade,other,vec(20,5,5));
            second=fmaxf(second,fminf(best,score));best=fmaxf(best,score);
            if(bounds){
                float v=affinity(shade,other,vec(38,8,8));
                runner=fmaxf(runner,fminf(peak,v));peak=fmaxf(peak,v);
            }
            aff+=score;
            count++;
        }
    }
    float strength=1.f/(1.f+.04f*distance);
    if constexpr(color){
        // Color supports an assignment with consistent appearance from
        // multiple views, but has lower weight than a depth measurement.
        float concord=sqrtf(best*second)*(1.f+aff/max(count,1));
        if(self.mask && self.strength>.29f && self.rho>p.x*(1.f+2.f*tol))c.free+=self.strength;
        c.same+=s.appearance*concord;
        if(hist.probability){
            float compatible=hist.get(plane,shade);
            c.same+=s.histogram*compatible*(best+.4f*second);
        }
        if(count>=2)c.same*=.65f+.35f*best;
        if(bounds){
            float evidence=bounds[plane].likelihood(shade);
            c.same+=s.envelope*evidence*(peak+.4f*runner);
        }
    }
    votes[id]=__floats2half2_rn(c.same*strength,c.free);
}
__global__ void combine(Lattice grid,const __half2* in,__half2* out,const float* guide,int stride){
    int x=blockIdx.x*32+threadIdx.x,y=blockIdx.y*4+threadIdx.y;
    if(!grid.in(x,y))return;
    int plane=blockIdx.z/grid.m,ref=blockIdx.z%grid.m;
    int id=grid.id(plane,ref,x,y);
    float center=guide[grid.tile(ref,x,y)];
    float2 local=__half22float2(in[id]);
    float a=local.x*2,b=local.y*2,w=2;
    #pragma unroll
    for(int i=0;i<4;i++){
        int dx=i==0?-stride:i==1?stride:0;
        int dy=i==2?-stride:i==3?stride:0;
        if(!grid.in(x+dx,y+dy))continue;
        float outer=guide[grid.tile(ref,x+dx,y+dy)];
        float mid=guide[grid.tile(ref,x+dx/2,y+dy/2)];
        float weight=__expf(-.055f*(fabsf(outer-center)+fabsf(mid-center)));
        auto q=__half22float2(in[grid.id(plane,ref,x+dx,y+dy)]);
        a+=weight*q.x;b+=weight*q.y;w+=weight;
    }
    out[id]=__floats2half2_rn(a/w,b/w);
}
struct Winner {
    int index;
    float score;
};
namespace visibility {
struct List {
    Winner a[4];
    GD void insert(Winner value){
        #pragma unroll
        for(int k=0;k<4;k++){
            if(value.score>a[k].score){
                Winner previous=a[k];a[k]=value;value=previous;
            }
        }
    }
};
}
template<bool Keep=false>
__global__ void classifyTiles(Geometry g,Lattice grid,const Surface* surfaces,const __half2* votes,
                             Winner* out,Settings s,atlas::View map,visibility::List* lists=nullptr){
    int x=blockIdx.x*32+threadIdx.x,y=blockIdx.y*4+threadIdx.y,v=blockIdx.z;
    if(!grid.in(x,y))return;
    auto r=grid.at(g,v,x,y);
    const auto& l=r.lens();
    Winner best{-1,0};
    visibility::List top{{best,best,best,best}};
    for(int k=0;k<grid.k;k++){
        auto e=__half22float2(votes[grid.id(k,v,x,y)]);
        if(e.x<s.modelCost*.25f)continue;
        auto a=surfaces[k];
        auto p=a.inverse(l,r.x,r.y);
        if(a.center.w<=0 || a.dist(l.center)<.02f*a.stats.y || !legal(r,p))continue;
        auto ray=l.point(r.x,r.y,p.x);
        auto d=minus3(ray,normal(a.center));
        float value=e.x/(1.f+e.y*1.5f+.04f*dot3(d,d)/sqr(a.center.w));
        if(s.atlas&1)value*=map.weight(k,ray,s.atlasGate);
        if(value>best.score)best={k,value};
        if constexpr(Keep)top.insert({k,value});
    }
    int key=grid.tile(v,x,y);
    if constexpr(Keep)lists[key]=top;
    out[key]=best;
}
__global__ void updateModels(Geometry g,Lattice grid,Tiles t,const Surface* surfaces,
                             const Winner* in,Winner* out,Settings s){
    int x=blockIdx.x*32+threadIdx.x,y=blockIdx.y*4+threadIdx.y,v=blockIdx.z;
    if(!grid.in(x,y))return;
    int id=grid.tile(v,x,y);
    auto best=in[id];
    auto r=grid.at(g,v,x,y);
    unsigned long long tried=0;
    float bestScore=0;
    for(int k=0;k<=4;k++){
        Winner alt=best;
        if(k){
            int u=x+(k==1)-(k==2),w=y+(k==3)-(k==4);
            if(!grid.in(u,w))continue;
            alt=in[grid.tile(v,u,w)];
            float delta=fabsf(r.gray()-grid.at(g,v,u,w).gray());
            alt.score*=.85f*__expf(-.06f*delta);
        }
        if(alt.index<0 || (tried&(1ull<<alt.index)))continue;
        tried|=1ull<<alt.index;
        auto a=surfaces[alt.index];
        auto p=a.inverse(r.lens(),r.x,r.y);
        if(!legal(r,p))continue;
        float score=0;
        for(int j=0;j<t.count;j++){
            int slot=t.at(v,r.x,r.y,j);
            if(slot==255)break;
            auto& link=r.node().link[slot];
            auto h=link.project(r.x,r.y,p.x);
            if(!g.contains(h))continue;
            auto q=pixel(h);
            int u=clipped(int(q.x)/grid.step,grid.w),w=clipped(int(q.y)/grid.step,grid.h);
            auto other=in[grid.tile(link.other,u,w)];
            if(other.index==alt.index)score+=fminf(.5f,other.score);
        }
        float value=alt.score+.22f*score;
        if(value>bestScore){best=alt;bestScore=value;}
    }
    best.score=.8f*best.score+.2f*bestScore;
    out[id]=best;
}
template<bool color>
__global__ void applyModels(Geometry g,Lattice grid,Tiles t,const Surface* surfaces,
                            const Winner* tile,const Measure* ties,Field in,Field out,Settings s,PlanarColor src,atlas::View map,histogram::Model hist,uchar* group){
    Ray r=threadRay(g);
    if(!g.in(r.x,r.y))return;
    int id=r.id();
    auto m=ties[id];
    auto p=in.plane[id];
    auto views=in.views[id];
    auto quality=in.quality[id];
    if(group)group[id]=0;
    if(s.support && quality==123){
        out.set(id,p,views,quality);return;
    }
    int x=r.x/grid.step,y=r.y/grid.step;
    float cut=s.modelCost;
    float4 winner{};int selected=-1;
    float3 shade{};
    if constexpr(color)shade=src(g,r.ref,r.x,r.y);
    for(int k=0;k<4;k++){
        int a=x+((k&1)?(r.x%grid.step<grid.step/2?-1:1):0);
        int b=y+((k&2)?(r.y%grid.step<grid.step/2?-1:1):0);
        if(!grid.in(a,b))continue;
        auto alt=tile[grid.tile(r.ref,a,b)];
        if(alt.index<0)continue;
        auto q=surfaces[alt.index].inverse(r.lens(),r.x,r.y);
        if(!legal(r,q))continue;
        float error=fabsf(m.rho-q.x)/q.x;
        if(m.mask && error>2*s.distance && m.strength>.7f)continue;
        auto peer=grid.at(g,r.ref,a,b);
        float delta=fabsf(r.gray()-peer.gray());
        if constexpr(color){
            if(m.mask && error>2*s.distance && m.strength>.35f && m.rho>q.x)continue;
            delta=separation(shade,src(g,r.ref,peer.x,peer.y));
        }
        float score=alt.score*__expf(-.028f*delta)*(k?.88f:1.f);
        if(m.mask && error<s.distance*1.5f)score*=2.f;
        else if constexpr(color){
            if(hist.probability)score*=1.f-s.colorGate*(1.f-hist.get(alt.index,shade));
        }
        if(score>cut){cut=score;winner=q;selected=alt.index;}
    }
    if(winner.x>0){
        if(group)group[id]=uchar(selected+1);
        p=winner;
        if(s.atlas&2)map.correct(selected,r,surfaces[selected],p,s);
        p.w=1.f/(10.f+cut);
        quality=124;
        views=0;
        for(int j=0;j<t.count;j++) {
            int slot=t.at(r.ref,r.x,r.y,j);
            if(slot==255)break;
            auto& link=r.node().link[slot];
            auto h=link.project(r.x,r.y,p.x);
            if(!g.contains(h))continue;
            auto q=pixel(h);
            int u=clipped(int(q.x)/grid.step,grid.w),v=clipped(int(q.y)/grid.step,grid.h);
            int other=tile[grid.tile(link.other,u,v)].index;
            if(other<0)continue;
            auto plane=surfaces[other].inverse(r.lens(),r.x,r.y);
            if(fabsf(plane.x-p.x)<2.f*s.distance*p.x)views|=1u<<slot;
        }
    }else if(m.mask){
        p.x=m.rho;
        views=m.mask;
    }
    out.set(id,p,views,quality);
}
}
