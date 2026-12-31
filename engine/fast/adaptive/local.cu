// Refit a local tangent in inverse depth, with independent cross-camera
// ties as observations. No regular image-grid slope is assumed in world space.
#include "tangent.cuh"
namespace idpe::adaptive {
namespace {
struct Observation {
    float rho,weight;
};
__global__ void verifyDepths(Geometry g,Tiles t,Field f,Settings s,Observation* out) {
    auto r=threadRay(g);
    if(!g.in(r.x,r.y))return;
    auto m=check(r,f,t,s);
    float strength=m.mask?m.strength:0.f;
    if(strength<.13f)strength=0;
    if(__popc(m.mask)==1)strength*=.65f;
    out[r.id()]={m.rho,fminf(1.8f,strength)};
}
struct Datum {
    float x,y,z,w;
    GD float weight(float a,float b,float c,float tolerance)const{
        float e=(z-a*x-b*y-c)/tolerance;
        return w/sqr(1.f+e*e);
    }
};
constexpr int rings=3, directions=8,N=rings*directions;
GD int2 delta(int lane,int radius) {
    int b=(lane&7);
    int scale=(lane<8)?max(1,radius/5):lane<16?max(2,radius/2):radius;
    int u=((b&3)==0)?0:(b<=3?1:-1);
    int v=((b+2)&3)==0?0:(b<2||b>6?1:-1);
    if(u*v!=0)scale=max(1,(scale*181+128)>>8);
    return make_int2(u*scale,v*scale);
}
__global__ void refit(Geometry g,Field in,Field out,Settings s,const Observation* measurements) {
    auto r=threadRay(g);
    if(!g.in(r.x,r.y))return;
    int id=r.id();
    float4 before=in.plane[id];
    unsigned mask=in.views[id];
    int quality=in.quality[id];
    out.set(id,before,mask,quality);
    if((s.support&&quality==123)||(s.hold&&quality==124))return;
    auto here=measurements[id];
    float center=r.gray();
    auto l=r.lens();
    int radius=s.localRadius;
    float u=1.f/float(radius);
    float weight=0;
    float pivot=here.rho,top=2.f*here.weight;
    float4 seed=before;
    bool borrow=!here.weight && s.local==3;
    if(borrow){
        #pragma unroll 1
        for(int k=0;k<N;k++){
            auto d=delta(k,radius);
            int x=r.x+d.x,y=r.y+d.y;
            if(!g.in(x,y))continue;
            int j=g.at(r.ref,x,y);
            auto q=measurements[j];
            if(q.weight<=top)continue;
            float w=q.weight*__expf(-.055f*fabsf(g.gray(r.ref,x,y)-center)-.6f*float(k/8));
            if(w>top){
                auto b=move(in.plane[j],-d.x,-d.y);
                b.x+=q.rho-in.plane[j].x;
                if(legal(r,b)){
                    top=w;seed=b;pivot=b.x;
                    mask=in.views[j];
                }
            }
        }
    }
    if(!(pivot>0))return;
    float inv=1.f/pivot;
    // Normalize x and y by the window radius. Center the dependent variable
    // before the solve to preserve subpixel changes at large depth.
    float a=seed.y*inv*radius,b=seed.z*inv*radius,c=0;
    float slack=clampf(1.1f/l.fx,.00038f,.008f)*s.localWidth;
    Datum samples[N];
    int count=0;
    #pragma unroll
    for(int k=0;k<N;k++){
        auto d=delta(k,radius);
        int x=clipped(r.x+d.x,g.w),y=clipped(r.y+d.y,g.h);
        float v=g.gray(r.ref,x,y);
        float mid=g.gray(r.ref,r.x+d.x/2,r.y+d.y/2);
        auto q=measurements[g.at(r.ref,x,y)];
        float w=q.weight*__expf(-.019f*fabsf(center-v)-.022f*fabsf(center-mid));
        if(x!=r.x+d.x || y!=r.y+d.y)w=0;
        float z=(q.rho-pivot)*inv;
        if(fabsf(z)>.04f+4.f*radius/l.fx)w=0;
        weight+=w;count+=w>.04f;
        samples[k]={d.x*u,d.y*u,z,w};
    }
    if(count<5 || weight<.65f)return;
    float confidence=0;
    #pragma unroll 1
    for(int it=0;it<3;it++){
        Equations f;
        float tol=it==0?fmaxf(4*slack,.6f*radius/l.fx):it==1?2.5f*slack:1.5f*slack;
        #pragma unroll
        for(int k=0;k<N;k++){
            auto t=samples[k];
            float w=t.weight(a,b,c,tol);
            f.add(t.x,t.y,t.z,w);
        }
        confidence=f.w;
        if(f.w<.5f)return;
        float dxx=f.xx-f.x*f.x/f.w,dxy=f.xy-f.x*f.y/f.w,dyy=f.yy-f.y*f.y/f.w;
        if(dxx*dyy-dxy*dxy<.00005f*sqr(f.w))return;
        f.add(0,0,0,here.weight*1.3f);
        if(!f.solve(a,b,c,.0001f))return;
    }
    if(confidence<.18f*weight)return;
    float trust=clampf(confidence/3.f,.25f,1.f);
    float4 p=before;
    if(borrow){
        if(confidence<1.5f || confidence<.52f*weight || fabsf(c)>4.f*slack)return;
        trust=1.f;
        p.w=fminf(.9f,before.w);
    }else if(fabsf(c)>3.f*slack)return;
    if(s.local>=2)p.x=before.x+trust*(pivot*(1.f+c)-before.x);
    p.y+=trust*(a*pivot*u-before.y);
    p.z+=trust*(b*pivot*u-before.z);
    if(legal(r,p))out.set(id,p,mask,borrow?121:quality);
}
}
void localFit(Geometry g,Tiles t,Field in,Field out,Settings s,Runtime& time){
    Buffer<Observation> measurements(g.size());
    dim3 block(32,4);
    verifyDepths<<<g.blocks(),block>>>(g,t,in,s,measurements.get());
    time.mark("verifydepth",g.step);
    refit<<<g.blocks(),block>>>(g,in,out,s,measurements.get());
    time.mark("tangent",g.step);
}
}
