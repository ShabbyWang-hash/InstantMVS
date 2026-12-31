#pragma once
#include "optics.cuh"
namespace idpe::focus {
// One tap per lane. No view matrix is stored. While the observations arrive,
// collect the statistics required after eliminating one latent albedo per tap.
struct System {
    float xx,xy,xz,yy,yz,zz;
    float3 b;
    FD void add(float3 g,float value,float w){
        xx+=w*g.x*g.x;xy+=w*g.x*g.y;xz+=w*g.x*g.z;
        yy+=w*g.y*g.y;yz+=w*g.y*g.z;zz+=w*g.z*g.z;
        b=plus(b,g,w*value);
    }
    FD float3 delta(float prior)const{
        float a=sum(xx)+prior,d=sum(yy)+1.5f*prior,f=sum(zz)+1.5f*prior;
        float s=sum(xy),t=sum(xz),e=sum(yz);
        float i=sum(b.x),j=sum(b.y),k=sum(b.z);
        // LDL elimination. The positive diagonal anchors unobservable slopes.
        float r=s/a,h=t/a;
        d=fmaxf(.25f*prior,d-s*r);e-=s*h;f-=h*t;
        j-=r*i;k-=h*i;
        float z=-(k-e*j/d)/fmaxf(.25f*prior,f-e*e/d);
        float y=-(j+e*z)/d;
        return {-(i+s*y+t*z)/a,y,z};
    }
};
struct Evidence {
    float3 shift;
    float score;
    unsigned mask;
    float velocity,contrast;
};
FD float normalize(float sample,float& dev){
    float d=sample-sum(sample)*(1.f/32);
    float v=sum(d*d);
    dev=sqrtf(v*(1.f/32));
    return d*rsqrtf(v+32*2.25f);
}
FD float3 reduced(float3 v){return {sum(v.x),sum(v.y),sum(v.z)};}
FD Evidence fit(const Rig& rig,Grid grid,int i,float3 plane,int l,Controls cfg,float slope){
    const int lane=threadIdx.x,ref=grid.ref(i);
    const auto& eye=rig.eyes[ref];
    float x=grid.x(i),y=grid.y(i);
    int views=min(cfg.views,eye.count);
    // Keep the physical stencil fixed through the last three levels.
    float pitch=float(1<<max(l,2));
    float du=((lane&7)-3.5f)*pitch,dv=((lane>>3)-1.5f)*pitch;
    float r=at(plane,du,dv),u=x+du,v=y+dv;
    float dev;
    float base=normalize(rig.gray(ref,u,v,l),dev);
    float maxv=0;
    if(lane<views){
        const auto& cam=eye.pair[lane];
        auto h=cam.project(x,y,plane.x);
        if(cam.legal(h,plane.x)&&rig.contains(xy(h))){
            auto g=cam.velocity(h);maxv=sqrtf(g.x*g.x+g.y*g.y);
        }
    }
    float speed=high(maxv),scale=(1<<l)/fmaxf(speed,1.e-5f);
    float factor=slope/(pitch*3.5f);
    float R=base,W=1,match=0,weight=0;
    float3 G{};
    System A{};
    unsigned mask=0;
    #pragma unroll 1
    for(int j=0;j<views;j++){
        const auto& cam=eye.pair[j];
        auto h=cam.project(u,v,r);
        auto p=xy(h);
        if(!__all_sync(full,cam.legal(h,r) && rig.contains(p,float(1<<(l+1)))))continue;
        auto f=cam.velocity(h);
        float mag=sqrtf(sq(f.x)+sq(f.y));
        float step=(1<<l)/fmaxf(1.e-6f,mag);
        float a=rig.gray(cam.other,p.x,p.y,l);
        float b=rig.gray(cam.other,p.x+f.x*step,p.y+f.y*step,l);
        float c=rig.gray(cam.other,p.x-f.x*step,p.y-f.y*step,l);
        float diff=(b-c)*.5f*(scale/step);
        float3 g={diff,du*factor*diff,dv*factor*diff};
        a-=sum(a)*(1.f/32);
        g=plus(g,reduced(g),-1.f/32);
        float inv=rsqrtf(sum(a*a)+32*2.25f);
        a*=inv;
        g=mul(plus(g,reduced(mul(g,a)),-a),inv);
        float corr=sum(base*a);
        float w=.2f/(.2f+fmaxf(0.f,1.f-corr));
        R+=a*w;G=plus(G,g,w);W+=w;
        A.add(g,a,w);
        match+=corr*w;weight+=w;
        if(corr>.42f)mask|=1u<<j;
    }
    A.add(G,R,-1.f/W);
    float3 d=A.delta(cfg.regularizer);
    float trust=fminf(1.f,1.f/fmaxf(1.e-6f,fabsf(d.x)+slope*(fabsf(d.y)+fabsf(d.z))));
    float3 shift=mul(make_float3(d.x,d.y*factor,d.z*factor),scale*trust);
    if(!mask || speed<1.e-5f || fabsf(shift.x)>.1f*plane.x)shift={};
    return {shift,weight?match/weight:-1.f,mask,speed,dev};
}
// Re-score after the final step. Retain alternative local maxima through all
// updates so cross-view support can overturn a locally sharper false mode.
__global__ void refine(const __grid_constant__ Rig rig,Grid grid,Bank* data,Controls cfg){
    int t=blockIdx.x*blockDim.y+threadIdx.y;
    if(t>=grid.size()*cfg.peaks)return;
    int i=t/cfg.peaks,m=t%cfg.peaks;
    Chart a=data[i].c[m];
    if(a.p.x<=0)return;
    float prior=a.score;
    const auto& eye=rig.eyes[grid.ref(i)];
    #pragma unroll 1
    for(int j=0;j<=cfg.passes;j++){
        int l=max(0,cfg.passes-1-j);
        auto obs=fit(rig,grid,i,a.p,l,cfg,cfg.slope);
        if(j==cfg.passes){
            a.score=.7f*obs.score+.3f*prior;
            a.mask=obs.mask;a.step=1.f/fmaxf(obs.velocity,1.e-4f);a.contrast=obs.contrast;
        }else{
            float3 b=plus(a.p,obs.shift);
            if(eye.inside(b))a.p=b;
        }
    }
    if(!threadIdx.x)data[i].c[m]=a;
}
}
