#include "ncc.cuh"
#include "paths.cuh"
#include "orientation.cuh"
namespace idpe::adaptive {
namespace {
template<int Width>
__global__ void sampleVolume(Geometry g,Tiles t,Settings s,uchar* grid) {
    int i=blockIdx.x*blockDim.y+threadIdx.y;
    if(i>=g.size())return;
    Ray r{g,i%g.w,(i/g.w)%g.h,i/g.n()};
    const auto& cam=r.lens();
    Patch<Width> ref(r);
    float step=(cam.hi-cam.lo)/s.sweep;
    int n=min(t.count,cam.count);
    #pragma unroll 1
    for(int a=threadIdx.x;a<s.sweep;a+=32){
        auto p=face(cam.lo+(a+.5f)*step);
        Summary h=rankPlane(r,t,p,ref,{},0);
        float val=h.total(n,s.visibility);
        if(s.orient==3){
            auto b=oriented(cam,r.x,r.y,p.x,s.up);
            if(legal(r,b))val=fminf(val,rankPlane(r,t,b,ref,{},0).total(n,s.visibility));
        }
        grid[size_t(i)*s.sweep+a]=uchar(clampf(112.f*val+.5f,0.f,255.f));
    }
}
template<int Width>
__global__ void pickDepth(Geometry g,Tiles t,const unsigned short* data,int n,Field out,Settings s) {
    int id=blockIdx.x*blockDim.y+threadIdx.y;
    if(id>=g.size())return;
    const unsigned short* row=data+size_t(n)*id;
    unsigned best=~0u;
    for(int j=threadIdx.x;j<n;j+=32)best=min(best,(unsigned(row[j])<<16)|unsigned(j));
    best=__reduce_min_sync(0xffffffffu,best);
    if(threadIdx.x!=0)return;
    int index=best&65535u;
    float u=0.f;
    if(index>0 && index+1<n){
        float a=row[index-1],b=row[index],c=row[index+1];
        if(b<a && b<c)u=.5f*(a-c)/(a+c-2.f*b);
    }
    Ray r{g,id%g.w,(id/g.w)%g.h,id/g.n()};
    auto& cam=r.lens();
    float rho=cam.lo+(index+.5f+u)*(cam.hi-cam.lo)/n;
    // Estimate slopes only from nearby, independently optimized winners
    // in the later propagation passes. The seed is fronto-parallel.
    auto p=face(rho,float(best>>16)/448.f);
    Patch<Width> ref(r);
    auto h=rankPlane(r,t,p,ref,{},0);
    if(s.orient==3){
        auto b=oriented(cam,r.x,r.y,rho,s.up);
        if(legal(r,b)){
            auto v=rankPlane(r,t,b,ref,{},0);
            if(v.total(t.count,s.visibility)<h.total(t.count,s.visibility)){
                b.w=p.w;p=b;h=v;
            }
        }
    }
    out.set(id,p,h.views(),0);
}
}
void sweep(Geometry g,Tiles t,Field out,Settings s,Runtime& time) {
    size_t samples=size_t(s.sweep)*g.size();
    Buffer<uchar> grid(samples);
    Buffer<unsigned short> accum(samples);
    accum.fill();
    dim3 threads(32,4);int blocks=up(g.size(),4);
    if(s.patch==6)sampleVolume<6><<<blocks,threads>>>(g,t,s,grid.get());
    else if(s.patch==5)sampleVolume<5><<<blocks,threads>>>(g,t,s,grid.get());
    else sampleVolume<3><<<blocks,threads>>>(g,t,s,grid.get());
    time.mark("sweep",g.step);
    switch(s.sweep){
    case 64:paths::aggregate<64>(g,grid.get(),accum.get(),s.smooth);break;
    case 128:paths::aggregate<128>(g,grid.get(),accum.get(),s.smooth);break;
    case 256:paths::aggregate<256>(g,grid.get(),accum.get(),s.smooth);break;
    case 512:paths::aggregate<512>(g,grid.get(),accum.get(),s.smooth);break;
    default:throw std::runtime_error("unknown volume extent");
    }
    time.mark("paths",g.step);
    if(s.patch==6)pickDepth<6><<<blocks,threads>>>(g,t,accum.get(),s.sweep,out,s);
    else if(s.patch==5)pickDepth<5><<<blocks,threads>>>(g,t,accum.get(),s.sweep,out,s);
    else pickDepth<3><<<blocks,threads>>>(g,t,accum.get(),s.sweep,out,s);
    time.mark("pick",g.step);
}
}
