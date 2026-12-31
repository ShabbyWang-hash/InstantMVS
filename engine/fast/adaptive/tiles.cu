// Multi-scale local plane proposals. One warp fits a plane to a square of
// stereo ties. Windows overlap by half, so a crossing edge need not own the
// only local hypothesis. Coordinates are normalized by the window radius.
#include "photos.cuh"
namespace idpe::adaptive {
namespace regions {
constexpr int chunk=4,N=64;
struct Model {
    float4 p;
    float4 color;
};
struct Grid {
    Model *cells;
    int w,h,step;
    AD int at(int view,int u,int v)const{return (view*h+v)*w+u;}
};
struct Layers {
    Grid level[4];
};
GD float sum(float a) {
    #pragma unroll
    for(int k=16;k;k/=2)a+=__shfl_xor_sync(0xffffffff,a,k);
    return a;
}
GD float maximum(float a) {
    #pragma unroll
    for(int k=16;k;k/=2)a=fmaxf(a,__shfl_xor_sync(0xffffffff,a,k));
    return a;
}
// Solve three equalities in a centred chart. Reject slender triangles
// whose tilt is determined by less than a small part of this window.
GD float4 plane(float4 a,float4 b,float4 c){
    float x=b.x-a.x,y=b.y-a.y,u=c.x-a.x,v=c.y-a.y;
    float m=x*v-y*u;
    if(!(a.w>0 && b.w>0 && c.w>0 && fabsf(m)>.085f))return {};
    float da=b.z-a.z,db=c.z-a.z;
    float h=(v*da-y*db)/m,k=(x*db-u*da)/m;
    return make_float4(a.z-h*a.x-k*a.y,h,k,0.f);
}
GD float offset(float4 p,float4 z) {
    return z.z-(p.x+z.x*p.y+z.y*p.z);
}
__global__ void measure(Geometry g,Tiles choices,Field field,Settings s,float2* data){
    auto r=threadRay(g);
    if(!g.in(r.x,r.y))return;
    auto m=check(r,field,choices,s);
    float w=m.mask?fminf(1.5f,m.strength):0;
    if(__popc(m.mask)==1)w*=.75f;
    if(w<.13f)w=0;
    data[r.id()]=make_float2(m.rho,w);
}
GD float tolerance(const Lens& l,Settings s){
    return s.tileTol*clampf(1.15f/l.fx,.00055f,.0055f);
}
// A consensus on the proposal sample can select the less common of two
// parallel surfaces. Re-rank the warp's candidates on a denser lattice of
// raw ties, independent of the random triple draws. Use every tie in small
// windows and cap the number of strata for larger ones.
GD float validate(Geometry g,const float2* data,int ref,int x0,int y0,int radius,
                  float4 p,float spread,float4* verify,float& population){
    int side=min(16,2*radius),n=side*side;
    float w=0;
    for(int i=threadIdx.x;i<n;i+=32){
        int dx=((2*(i%side)+1)*radius)/side-radius;
        int dy=((2*(i/side)+1)*radius)/side-radius;
        int x=x0+dx,y=y0+dy;
        float2 z=g.in(x,y)?data[g.at(ref,x,y)]:make_float2(0,0);
        verify[i]=make_float4(float(dx)/radius,float(dy)/radius,z.x,z.y);
        w+=z.y;
    }
    __syncwarp();
    population=sum(w);
    float score=0;
    if(p.w>0){
        float inv=1.f/(2.7f*p.x*spread);
        #pragma unroll 4
        for(int i=0;i<n;i++){
            auto z=verify[i];
            float hit=fmaxf(0,1.f-sqr(offset(p,z)*inv));
            score+=z.w*hit*hit;
        }
    }
    return score;
}
template<bool Verify>
__global__ void fit(Geometry g,const float2* data,PlanarColor src,Grid grid,Settings s){
    __shared__ float4 sampled[chunk][N];
    int tid=blockIdx.x*chunk+threadIdx.y,lane=threadIdx.x;
    if(tid>=grid.w*grid.h*g.m)return;
    auto obs=sampled[threadIdx.y];
    int ref=tid/(grid.w*grid.h);
    int u=tid%grid.w,v=tid/grid.w%grid.h;
    int x0=u*grid.step,y0=v*grid.step;
    if(!lane)grid.cells[tid]={};
    Random rng((tid*32u+lane)^s.seed);
    float radius=float(grid.step);
    float3 shades[2];
    float total=0;
    #pragma unroll
    for(int i=0;i<2;i++){
        int k=lane+32*i;
        float4 best={};
        float3 color={};
        #pragma unroll
        for(int j=0;j<4;j++){
            int x=x0+int((k%8+rng.value())*radius*.25f)-grid.step;
            int y=y0+int((k/8+rng.value())*radius*.25f)-grid.step;
            if(!g.in(x,y))continue;
            auto m=data[g.at(ref,x,y)];
            if(m.y>best.w){
                best=make_float4((x-x0)/radius,(y-y0)/radius,m.x,m.y);
                color=src(g,ref,x,y);
            }
        }
        obs[k]=best;shades[i]=color;
        total+=best.w;
    }
    __syncwarp();
    total=sum(total);
    if(total<4.f)return;
    float4 best={};
    const Lens& l=g.nodes[ref].lens;
    float spread=tolerance(l,s);
    #pragma unroll 1
    for(int j=0;j<4;j++){
        auto p=plane(obs[32*(j&1)+lane],obs[rng.index(N)],obs[rng.index(N)]);
        if(!l.inside(p.x))continue;
        float inv=1.f/(2.7f*p.x*spread);
        float w=0;
        #pragma unroll 8
        for(int k=0;k<N;k++){
            float4 z=obs[k];
            float q=fmaxf(0,1.f-sqr(offset(p,z)*inv));
            w+=z.w*q*q;
        }
        if(w>best.w){p.w=w;best=p;}
    }
    float high=maximum(best.w);
    if(high<fmaxf(3.f,total*s.tileMin))return;
    if constexpr(Verify){
        __shared__ float4 verify[chunk][256];
        if(s.tileCheck==2 || high<.70f*total){
            float population;
            best.w=validate(g,data,ref,x0,y0,grid.step,best,spread,verify[threadIdx.y],population);
            high=maximum(best.w);
            if(high<fmaxf(3.f,population*s.tileMin))return;
        }
    }
    int leader=__ffs(__ballot_sync(0xffffffff,best.w==high))-1;
    float4 p=make_float4(__shfl_sync(0xffffffff,best.x,leader),__shfl_sync(0xffffffff,best.y,leader),
                         __shfl_sync(0xffffffff,best.z,leader),0);
    float3 avg={};
    #pragma unroll 1
    for(int it=0;it<3;it++){
        Equations f;
        float inv=1.f/((it==0?3.5f:it==1?2.5f:2.f)*p.x*spread);
        float3 shade={};
        #pragma unroll
        for(int i=0;i<2;i++){
            float4 a=obs[lane+i*32];
            float d=offset(p,a);
            float w=a.w*sqr(fmaxf(0.f,1.f-sqr(d*inv)));
            f.add(a.x,a.y,d,w);
            shade=madd(shades[i],w,shade);
        }
        f.w=sum(f.w);f.x=sum(f.x);f.y=sum(f.y);f.z=sum(f.z);
        f.xx=sum(f.xx);f.xy=sum(f.xy);f.yy=sum(f.yy);f.xz=sum(f.xz);f.yz=sum(f.yz);
        float a,b,c;
        if(f.w<fmaxf(2.5f,total*s.tileMin*.75f) || !f.solve(a,b,c))return;
        float xx=f.xx/f.w-sqr(f.x/f.w),yy=f.yy/f.w-sqr(f.y/f.w);
        float xy=f.xy/f.w-f.x*f.y/sqr(f.w);
        float area=sqrtf(fmaxf(0.f,xx*yy-xy*xy));
        if(area<.023f)return;
        p.x+=c;p.y+=a;p.z+=b;
        if(!l.inside(p.x))return;
        if(it==2){
            p.w=f.w/total*clampf(f.w/12.f,.15f,1.f)*clampf(area*6,.25f,1.f);
            avg=scale3(vec(sum(shade.x),sum(shade.y),sum(shade.z)),1.f/f.w);
        }
    }
    if(!lane){
        p.y/=radius;p.z/=radius;
        grid.cells[tid]={p,coeff(avg,total)};
    }
}
struct Selection {
    float4 q{};
    float merit=0;
    GD void offer(float4 p,float v) {
        if(v>merit){q=p;merit=v;}
    }
};
__global__ void apply(Geometry g,Tiles t,Field in,Field out,Settings s,const float2* data,
                      PlanarColor src,Layers layers){
    Ray r=threadRay(g);
    if(!g.in(r.x,r.y))return;
    int id=r.id();
    auto p=in.plane[id];
    int quality=in.quality[id];
    unsigned bits=in.views[id];
    out.set(id,p,bits,quality);
    if((quality==123 && s.support)||(quality==124 && s.hold))return;
    float2 z=data[id];
    auto shade=src(g,r.ref,r.x,r.y);
    float tol=tolerance(r.lens(),s);
    float unit=1.f/(tol*z.x);
    Selection close,far;
    #pragma unroll 1
    for(int l=0;l<s.tileLevels;l++){
        auto grid=layers.level[l];
        int left=r.x/grid.step,top=r.y/grid.step;
        #pragma unroll
        for(int i=0;i<4;i++){
            int u=left+(i&1),v=top+(i>>1);
            auto a=grid.cells[grid.at(r.ref,u,v)];
            if(!(a.p.w>0))continue;
            int dx=r.x-u*grid.step,dy=r.y-v*grid.step;
            auto q=move(a.p,dx,dy);
            if(!legal(r,q))continue;
            float error=fabsf(q.x-z.x)*unit;
            float color=separation(normal(a.color),shade);
            float cost=clampf(.018f*color,0,2.5f)+.65f*(dx*dx+dy*dy)/sqr(float(grid.step));
            float support=q.w*__expf(-cost);
            if(error<3.5f){
                close.offer(q,support/(1.f+.28f*error*error));
            }else if(s.tileMode>=2 && z.y<.38f) {
                far.offer(q,support);
            }
        }
    }
    if(close.merit<.025f && far.merit<.11f)return;
    Patch<5> patch(r);
    auto evaluate=[&](float4 trial){return rankPlane(r,t,trial,patch,in,.075f);};
    auto value=[&](Summary k){return k.total(min(t.count,r.lens().count),.18f);};
    auto self=evaluate(p);
    float best=value(self)-.025f*clampf(z.y,0,1);
    #pragma unroll 1
    for(int j=0;j<2;j++){
        auto alt=j?far:close;
        if(alt.merit<(j?.11f:.025f))continue;
        auto q=alt.q;
        auto scores=evaluate(q);
        float loss=value(scores);
        float bias=s.tileBias*sqrtf(alt.merit);
        // A distant jump requires actual photo evidence. In a nearly
        // featureless patch permit the regression to improve the tangent
        // of an existing, independently supported point.
        if(j && (scores.a>.68f || (!scores.count && alt.merit<.32f)))continue;
        if(!j && scores.a>.95f && z.y<.2f && alt.merit<.20f)continue;
        if(loss-bias<best && (scores.views() || (!j && bits))){
            best=loss-bias;
            q.w=fminf(loss,1.25f-alt.merit);
            bool freeze=s.tileMode==3 && alt.merit>.18f;
            out.set(id,q,scores.views()?scores.views():bits,freeze?118:j?117:quality);
        }
    }
}
}
void regionFit(Geometry g,Tiles t,Field in,Field out,pictures::Pictures& images,Settings s,Runtime& time){
    using namespace regions;
    Buffer<float2> data(g.size());
    PlanarColor src{images.raw.get(),images.stride(),images.w,images.h};
    measure<<<g.blocks(),dim3(32,4)>>>(g,t,in,s,data.get());
    time.mark("regionties",g.step);
    Layers layers{};
    Buffer<Model> models[4];
    for(int i=0;i<s.tileLevels;i++){
        int radius=s.tileSize<<i;
        int w=(g.w-1)/radius+2,h=(g.h-1)/radius+2;
        models[i].reset(w*h*g.m);
        auto grid=layers.level[i]=Grid{models[i].get(),w,h,radius};
        if(s.tileCheck)fit<true><<<up(w*h*g.m,chunk),dim3(32,chunk)>>>(g,data.get(),src,grid,s);
        else fit<false><<<up(w*h*g.m,chunk),dim3(32,chunk)>>>(g,data.get(),src,grid,s);
    }
    time.mark("regionfit",g.step);
    apply<<<g.blocks(),dim3(32,4)>>>(g,t,in,out,s,data.get(),src,layers);
    time.mark("regionassign",g.step);
}
}
