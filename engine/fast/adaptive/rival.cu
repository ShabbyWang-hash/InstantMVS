// Compare two independent plane searches on the same calibrated rays.
// Never average depths across an occlusion. A score must survive a second
// photometric scale and two independent sets of source depth estimates.
#include "ncc.cuh"
namespace idpe::adaptive {
namespace {
struct Track {
    float score;
    float4 plane;
    int quality;
    unsigned views;
};
struct Evidence {
    float best=0,second=0,mass=0;
    unsigned mask=0;
    int slot=-1;
    GD void add(float a,int k){
        mass+=a;
        if(a>best){second=best;best=a;slot=k;}
        else second=fmaxf(a,second);
        if(a>.21f)mask|=1u<<k;
    }
    GD float total()const{
        // Two good views help more than many nearly uninformative ones.
        return best+.46f*second+.18f*fminf(1.f,mass-best-second);
    }
};
GD float confirm(const Ray& r,float4 p,float dx,float dy,float scale,float z,float4 q){
    float rho=q.x+dx*q.y+dy*q.z;
    if(!(rho>0))return 0;
    float diff=rho*z-p.x;
    float drift=diff*scale;
    float relative=fminf(800.f,.31f*r.lens().fx)*diff/p.x;
    return 1.f/(1.f+sqr(drift)+sqr(relative));
}
GD Track test(const Ray& r,Geometry fine,Tiles t,Field a,Field b,
              const Patch<5>& patch,const Patch<3>& detail,int ix,int iy,
              float4 p,int quality,unsigned old,float weight){
    Evidence support;
    float blend=clampf((patch.contrast*patch.sum)/(patch.contrast*patch.sum+9.f),.08f,.45f);
    // The finer grid has centers on either side of the reference ray.
    // Vary the sampled child across space but hold it fixed for every plane.
    Ray child{fine,ix,iy,r.ref};
    auto next=lift(p,.5f*ix-.25f-r.x,.5f*iy-.25f-r.y);
    for(int j=0;j<t.count;j++){
        int slot=t.at(r.ref,r.x,r.y,j);
        if(slot==255)break;
        auto& link=r.node().link[slot];
        Warp H(r,p,link);
        if(!H.valid(r.g))continue;
        float coarse=patch.score(r.g,link.other,H);
        if(coarse>1.15f)continue;
        auto pos=pixel(H.h);
        int u=clipped(__float2int_rn(pos.x),r.g.w),v=clipped(__float2int_rn(pos.y),r.g.h);
        int id=r.g.at(link.other,u,v);
        float scale=1.8f*link.sensitivity(H.h);
        float one=confirm(r,p,pos.x-u,pos.y-v,scale,H.h.z,a.plane[id]);
        float two=confirm(r,p,pos.x-u,pos.y-v,scale,H.h.z,b.plane[id]);
        float along=.60f*fmaxf(one,two)+.40f*fminf(one,two);
        Warp hf(child,next,child.node().link[slot]);
        float precise=detail.score(fine,link.other,hf,2);
        float photo=coarse+blend*(fminf(precise,1.05f)-coarse);
        float shift=fabsf(r.g.grayAt(link.other,H.h)-r.gray());
        float merit=__expf(-3.6f*photo-.011f*fminf(shift,60.f));
        merit*=(1.f+3.f*weight*along)/(1.f+3.f*weight);
        support.add(merit,slot);
    }
    float value=support.total();
    if(quality>=128)value*=1.04f;
    p.w=clampf(-__logf(fmaxf(1.e-7f,support.best))*(1.f/3.6f),0.f,2.f);
    unsigned mask=support.mask?support.mask:support.slot>=0?1u<<support.slot:old;
    return {value,p,quality,mask};
}
GD float4 mix(float4 a,float4 b,float w){
    return make_float4(a.x+w*(b.x-a.x),a.y+w*(b.y-a.y),a.z+w*(b.z-a.z),0);
}
__global__ void select(Geometry g,Geometry fine,Tiles t,Field a,Field b,Field out,Settings s){
    Ray r=threadRay(g);
    if(!g.in(r.x,r.y))return;
    int i=r.id();
    auto p=a.plane[i],q=b.plane[i];
    auto hash=mix32(i^s.seed);
    int x=clipped(2*r.x+int(hash&1),fine.w),y=clipped(2*r.y+int((hash>>1)&1),fine.h);
    Patch<5> patch(r);
    Patch<3> detail({fine,x,y,r.ref},2);
    auto one=test(r,fine,t,a,b,patch,detail,x,y,p,a.quality[i],a.views[i],s.rivalWeight);
    auto two=test(r,fine,t,a,b,patch,detail,x,y,q,b.quality[i],b.views[i],s.rivalWeight);
    Track win=two.score>one.score?two:one;
    if(win.score<1.e-6f){out.set(i,p,a.views[i],a.quality[i]);return;}
    float close=fminf(p.x,q.x)*clampf(1.f/r.lens().fx,.0005f,.008f);
    if(s.rival>=3 && fabsf(p.x-q.x)<close &&
       fabsf(p.y-q.y)+fabsf(p.z-q.z)<close*.6f){
        float4 average=mix(p,q,two.score/(one.score+two.score));
        if(legal(r,average)){
            auto mid=test(r,fine,t,a,b,patch,detail,x,y,average,win.quality,win.views,s.rivalWeight);
            if(mid.score>=.98f*win.score)win=mid;
        }
    }
    if(s.rival==4 && win.score<.6f){
        int slot=win.views?__ffs(win.views)-1:t.at(r.ref,r.x,r.y,0);
        for(int k=0;k<2;k++){
            auto z=crossProposal(r,k?a:b,win.plane.x,slot);
            if(!legal(r,z))continue;
            auto a2=test(r,fine,t,a,b,patch,detail,x,y,z,0,0,s.rivalWeight);
            if(a2.score>win.score*1.03f)win=a2;
        }
    }
    out.set(i,win.plane,win.views,win.quality);
}
}
void compareSearches(Geometry g,Geometry fine,Tiles t,Field a,Field b,Field out,Settings s){
    select<<<g.blocks(),dim3(32,4)>>>(g,fine,t,a,b,out,s);
    CUDA(cudaGetLastError());
}
}
