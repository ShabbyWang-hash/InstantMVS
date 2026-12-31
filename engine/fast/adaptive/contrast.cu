// Sparse global inverse-depth proposals for local DPE. The contrast
// descriptor selects modes only. Test each with a full projective patch
// against exactly the same source set as the incoming plane.
#include "ncc.cuh"
#include "contrast.h"
namespace idpe::adaptive {
namespace contrast {
struct Pack {
    cudaArray_t array=nullptr;
    cudaSurfaceObject_t surface=0;
    cudaTextureObject_t texture=0;
    Pack(Geometry g){
        auto format=cudaCreateChannelDesc<uchar4>();
        CUDA(cudaMalloc3DArray(&array,&format,make_cudaExtent(g.w,g.h,g.m),cudaArrayLayered|cudaArraySurfaceLoadStore));
        cudaResourceDesc res{};
        res.resType=cudaResourceTypeArray;res.res.array.array=array;
        cudaTextureDesc td{};td.filterMode=cudaFilterModeLinear;
        td.readMode=cudaReadModeNormalizedFloat;
        td.addressMode[0]=td.addressMode[1]=cudaAddressModeClamp;
        CUDA(cudaCreateTextureObject(&texture,&res,&td,nullptr));
        CUDA(cudaCreateSurfaceObject(&surface,&res));
    }
    Pack(const Pack&)=delete;
    ~Pack(){
        if(surface)cudaDestroySurfaceObject(surface);
        if(texture)cudaDestroyTextureObject(texture);
        if(array)cudaFreeArray(array);
    }
};
GD unsigned char quantize(float v){return (unsigned char)__float2uint_rn(clampf(v,0,255));}
__global__ void describe(Geometry g,cudaSurfaceObject_t surface){
    Ray r=threadRay(g);
    if(!g.in(r.x,r.y))return;
    int v=r.ref,x=r.x,y=r.y;
    float c=r.gray();
    float a=g.gray(v,x+1,y)-g.gray(v,x-1,y);
    float b=g.gray(v,x,y+1)-g.gray(v,x,y-1);
    float d=2*c-.5f*(g.gray(v,x-2,y)+g.gray(v,x+2,y)+g.gray(v,x,y-2)+g.gray(v,x,y+2));
    auto desc=make_uchar4(quantize(c),quantize(128+a),quantize(128+b),quantize(128+d));
    surf2DLayeredwrite(desc,surface,4*x,y,v);
}
GD Descriptor read(cudaTextureObject_t texture,int view,float x,float y){
    float4 a=tex2DLayered<float4>(texture,x+.5f,y+.5f,view);
    return {255*a.x,255*a.y-128,255*a.z-128,255*a.w-128};
}
template<bool warp>
GD float evidence(Geometry g,Ray r,Tiles t,cudaTextureObject_t image,Descriptor ref,float rho){
    float acc=0,weight=0;
    #pragma unroll 1
    for(int j=0;j<t.count;j++){
        int slot=t.at(r.ref,r.x,r.y,j);
        if(slot==255)break;
        const auto& l=r.node().link[slot];
        auto q=l.project(r.x,r.y,rho);
        if(!(q.z>.1f))continue;
        auto uv=pixel(q);
        if(uv.x<1||uv.x>=g.w-1||uv.y<1||uv.y>=g.h-1)continue;
        auto m=read(image,l.other,uv.x,uv.y);
        if constexpr(warp){
            float ax=l.u.x-uv.x*l.u.z,ay=l.u.y-uv.y*l.u.z;
            float bx=l.v.x-uv.x*l.v.z,by=l.v.y-uv.y*l.v.z;
            float scale=rsqrtf(fmaxf(.01f,ax*by-ay*bx));
            float x=(ax*m.x+ay*m.y)*scale;
            m.y=(bx*m.x+by*m.y)*scale;m.x=x;
        }
        acc+=ref.similarity(m);weight+=1;
    }
    return acc*rsqrtf(fmaxf(1,weight));
}
template<int bins>
GD unsigned shortlist(const float* score,int rank){
    Peaks p;
    #pragma unroll 4
    for(int k=threadIdx.x;k<bins;k+=32){
        if(k>0 && k+1<bins)p.add(local(score[k-1],score[k],score[k+1],k));
    }
    unsigned out=0;
    #pragma unroll
    for(int k=0;k<4;k++){
        unsigned best=__reduce_max_sync(0xffffffffu,p.a);
        if(k==rank)out=best;
        p.remove(best);
    }
    return out;
}
template<int bins,bool warp>
__global__ void search(Geometry g,Tiles t,Field f,cudaTextureObject_t image,Settings s,unsigned* stats){
    __shared__ float profile[4][bins];
    int i=blockIdx.x*4+threadIdx.y;
    if(i>=g.size())return;
    Ray r{g,i%g.w,(i/g.w)%g.h,i/g.n()};
    auto ref=read(image,r.ref,r.x,r.y);
    if(ref.power()<s.contrastMin*s.contrastMin)return;
    // No reads of neighboring plane estimates. Each warp owns one location.
    constexpr unsigned all=0xffffffffu;
    int lane=threadIdx.x;
    float lo=r.lens().lo,step=(r.lens().hi-lo)/bins;
    auto row=profile[threadIdx.y];
    #pragma unroll 2
    for(int k=lane;k<bins;k+=32)
        row[k]=evidence<warp>(g,r,t,image,ref,lo+(k+.5f)*step);
    __syncwarp(all);
    unsigned packed=shortlist<bins>(row,lane/7);
    bool incumbent=lane==28;
    auto input=f.plane[i];
    float rho=lo+(index(packed)+.5f+.25f*(lane%7-3))*step;
    float4 p=incumbent?input:face(rho);
    float value=FLT_MAX;
    unsigned mask=0;
    if(incumbent || (lane<28 && packed)){
        float affinity=evidence<warp>(g,r,t,image,ref,p.x);
        Patch<3> patch(r);
        auto q=rankPlane(r,t,p,patch,{},0);
        float photo=q.total(min(r.lens().count,t.count),s.visibility);
        p.w=photo;mask=q.views();
        if(incumbent || (affinity>0 && mask && photo<.7f)){
            value=4.f+photo-s.contrastGain*affinity+(incumbent?0:s.contrastCost);
        }
    }
    // Values are positive under the validated gain range, so unsigned
    // reductions preserve order. On equal costs favor the incoming plane.
    unsigned best=__reduce_min_sync(all,__float_as_uint(value));
    unsigned winners=__ballot_sync(all,__float_as_uint(value)==best);
    int pick=31-__clz(winners);
    __syncwarp(all);
    if(lane==pick && !incumbent)f.set(i,p,mask,0);
    if(!lane&&stats){
        atomicAdd(stats,1u);
        if(pick!=28)atomicAdd(stats+1,1u);
    }
}
template<int bins>
void apply(Geometry g,Tiles t,Field f,Settings s,cudaTextureObject_t image,unsigned* stats){
    if(s.contrastWarp)search<bins,true><<<up(g.size(),4),dim3(32,4)>>>(g,t,f,image,s,stats);
    else search<bins,false><<<up(g.size(),4),dim3(32,4)>>>(g,t,f,image,s,stats);
}
}
void proposeContrast(Geometry g,Tiles t,Field f,Settings s,Runtime& time){
    contrast::Pack descriptors(g);
    contrast::describe<<<g.blocks(),dim3(32,4)>>>(g,descriptors.surface);
    Buffer<unsigned> stats;
    if(s.profile){stats.reset(2);stats.fill();}
    time.mark("contrast_pack",g.step);
    switch(s.contrastBins){
#define SAMPLES(N) case N:contrast::apply<N>(g,t,f,s,descriptors.texture,stats.get());break
        SAMPLES(128);SAMPLES(256);SAMPLES(512);SAMPLES(1024);
#undef SAMPLES
        default:throw std::runtime_error("bad contrast resolution");
    }
    time.mark("contrast_search",g.step);
    if(s.profile){
        unsigned v[2];stats.read(v);
        std::cout<<"contrast scanned "<<v[0]<<" changed "<<v[1]<<" total "<<g.size()<<std::endl;
    }
}
}
