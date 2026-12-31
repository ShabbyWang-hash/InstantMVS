#include "ncc.cuh"
#include "peak_consensus.h"
#include "mutual.h"
namespace idpe::adaptive {
namespace peak {
constexpr unsigned all=0xffffffff;
GD float sum32(float v){
    #pragma unroll
    for(int d=16;d;d/=2)v+=__shfl_xor_sync(all,v,d);
    return v;
}
struct Grid {
    int w,h,step,offset;
    float4* plane;
    float* weight;
    GD int id(int x,int y,int ref)const{return (ref*h+y)*w+x;}
};
struct Sample {
    float weight,centered;
    int x,y;
    GD bool setup(Ray r,int pitch){
        int lane=threadIdx.x;
        int k=lane+1+(lane>=4)+(lane>=28);
        x=((k%6)*2-5)*pitch;y=((k/6)*2-5)*pitch;
        float luma=r.g.gray(r.ref,r.x+x,r.y+y)-r.gray();
        float w=__expf(-.02f*sqrtf(float(x*x+y*y))-fabsf(luma)*(1.f/18.f));
        weight=w/sum32(w);
        float d=luma-sum32(weight*luma);
        float variance=sum32(weight*d*d);
        if(!(variance>.36f))return false;
        centered=weight*d*rsqrtf(variance);
        return true;
    }
    GD float score(Geometry g,int view,float3 h)const{
        float t=g.grayAt(view,h);
        float d=t-sum32(weight*t);
        float variance=sum32(weight*d*d);
        return variance>.36f?clampf(sum32(centered*d)*rsqrtf(variance),-1,1):-2.f;
    }
};
GD Consensus collect(Ray r,Field field,Settings s,int space,float pitch){
    Consensus total;
    int i=r.id();
    auto p=field.plane[i];
    if(!legal(r,p))return total;
    Sample ref;
    if(!ref.setup(r,space))return total;
    unsigned mask=s.peaks==1?field.views[i]:((1u<<min(s.peakViews,r.lens().count))-1u);
    float scale=p.x/r.lens().fx;
    while(mask){
        int slot=__ffs(mask)-1;mask&=mask-1;
        if(slot>=r.lens().count)continue;
        const auto& link=r.node().link[slot];
        Warp H(r,p,link);
        if(!H.valid(r.g))continue;
        float j=link.sensitivity(H.h);
        if(!(j*p.x>18.f*pitch))continue;
        auto uv=pixel(H.h);
        int u=clipped(__float2int_rn(uv.x),r.g.w),v=clipped(__float2int_rn(uv.y),r.g.h);
        auto q=move(field.plane[r.g.at(link.other,u,v)],uv.x-u,uv.y-v);
        float error=(q.x*H.h.z-p.x)/p.x;
        // A measured surface in front of this depth may be occluding it.
        if(!(fabsf(error)<.03f))continue;
        float trust=.15f+.85f/(1.f+sqr(error/.004f));
        auto t=scale3(link.shift,pitch/j);
        auto b=H.at(ref.x,ref.y);
        auto a=madd(t,-2.f,b),e=madd(t,2.f,b);
        if(!__all_sync(all,r.g.contains(a) && r.g.contains(e)))continue;
        float left=ref.score(r.g,link.other,a);
        float l=ref.score(r.g,link.other,madd(t,-1.f,b));
        float c=ref.score(r.g,link.other,b);
        float d=ref.score(r.g,link.other,madd(t,1.f,b));
        float right=ref.score(r.g,link.other,e);
        if(fminf(left,right)<-1.001f)continue;
        auto point=locate(left,l,c,d,right);
        total.observe(point,j*scale/pitch,trust);
    }
    return total;
}
__global__ void sampleGrid(Geometry g,Field field,Grid grid,Settings s,int space,float pitch){
    int u=4*blockIdx.x+threadIdx.y,v=blockIdx.y,ref=blockIdx.z;
    if(u>=grid.w)return;
    int k=grid.id(u,v,ref);
    int x=u*grid.step+grid.offset,y=v*grid.step+grid.offset;
    Consensus total;float4 p{};
    int border=5*space+1;
    if(x>=border && y>=border && x<g.w-border && y<g.h-border){
        Ray r{g,x,y,ref};
        p=field.plane[r.id()];
        total=collect(r,field,s,space,pitch);
    }
    if(threadIdx.x)return;
    float prior=s.peakPrior;
    float rhoScale=p.x/g.nodes[ref].lens.fx;
    float move=clampf(total.estimate(prior),-10.f,10.f);
    p.w=move*rhoScale;
    grid.plane[k]=p;
    float confidence=total.precision/(total.precision+prior);
    grid.weight[k]=confidence*clampf(total.mass*1.7f,0,1);
}
// Only the read phase above consults other image depths. Here every
// thread owns its sole depth and computes a discontinuity-aware blend.
__global__ void scatter(Geometry g,Field field,Grid grid,Settings s){
    Ray r=threadRay(g);
    if(!g.in(r.x,r.y))return;
    int i=r.id();
    auto p=field.plane[i];
    if(!(p.x>0))return;
    float a=float(r.x-grid.offset)/grid.step,b=float(r.y-grid.offset)/grid.step;
    int x=__float2int_rd(a),y=__float2int_rd(b);
    float rhoScale=p.x/r.lens().fx;
    float w=0,delta=0;
    #pragma unroll
    for(int k=0;k<4;k++){
        int u=x+(k&1),v=y+(k>>1);
        if(unsigned(u)>=unsigned(grid.w)||unsigned(v)>=unsigned(grid.h))continue;
        int j=grid.id(u,v,r.ref);
        float4 q=grid.plane[j];
        auto h=move(q,r.x-grid.offset-u*grid.step,r.y-grid.offset-v*grid.step);
        float mass=(1-fabsf(a-u))*(1-fabsf(b-v))*grid.weight[j];
        mass*=affinity(h.x-p.x,s.peakBand*rhoScale);
        w+=mass;delta+=mass*q.w;
    }
    if(!(w>.01f))return;
    float amount=s.peakMix*delta/(w+.08f);
    if(s.peaks>=3 && s.peaks<7 && ((s.support && field.quality[i]==123) || (s.hold && field.quality[i]==124)))amount*=.2f;
    float4 updated=p;
    updated.x+=amount;
    updated.y*=updated.x/p.x;updated.z*=updated.x/p.x;
    if(legal(r,updated))field.plane[i]=updated;
}
}
}
#include "mutual.cuh"
#include "separate.cuh"
#include "challenge.cuh"
namespace idpe::adaptive {
void refinePeaks(Geometry g,Field field,Settings s,Runtime& time,const std::vector<std::unique_ptr<Level>>& pyramid){
    int w=up(g.w,s.peakStep),h=up(g.h,s.peakStep);
    size_t n=size_t(w)*h*g.m;
    Buffer<float4> points(n);
    Buffer<float> weights(n);
    for(int j=0;j<s.peakRounds;j++){
        int offset=(2*j+s.peakStep/2)%s.peakStep;
        peak::Grid grid{w,h,s.peakStep,offset,points.get(),weights.get()};
        bool wide=s.peaks==4 && j+1<s.peakRounds;
        if(s.peaks>=5){
            mutual::Footprints fp{{g.image,pyramid[2]->g.image,pyramid[s.peakWide]->g.image},1<<s.peakWide};
            dim3 blocks(up(w,4),h,g.m),threads(32,4);
            if(s.peaks==8)mutual::separate<false><<<blocks,threads>>>(g,field,grid,s,fp);
            else if(s.peaks==9)mutual::separate<true><<<blocks,threads>>>(g,field,grid,s,fp);
            else mutual::estimateField<<<blocks,threads>>>(g,field,grid,s,fp);
        }else peak::sampleGrid<<<dim3(up(w,4),h,g.m),dim3(32,4)>>>(g,field,grid,s,wide?2*s.peakSpace:s.peakSpace,wide?2*s.peakPitch:s.peakPitch);
        CUDA(cudaGetLastError());time.mark("observations",g.step);
        peak::scatter<<<g.blocks(),dim3(32,4)>>>(g,field,grid,s);
        CUDA(cudaGetLastError());time.mark("displacement",g.step);
    }
}
}
