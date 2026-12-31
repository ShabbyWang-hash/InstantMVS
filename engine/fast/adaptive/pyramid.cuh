#pragma once
#include "model.cuh"
namespace idpe::adaptive {
static __global__ void firstImage(Geometry g,const uchar* y,size_t stride,cudaSurfaceObject_t surface,bool fp32){
    Ray r=threadRay(g);
    if(!g.in(r.x,r.y))return;
    float value=y[stride*r.ref+r.y*g.w+r.x];
    if(fp32)surf2DLayeredwrite(value,surface,r.x*4,r.y,r.ref);
    else surf2DLayeredwrite(__half_as_ushort(__float2half(value)),surface,r.x*2,r.y,r.ref);
}
static __global__ void reduceImage(Geometry g,Geometry fine,cudaSurfaceObject_t surface,bool fp32){
    Ray r=threadRay(g);
    if(!g.in(r.x,r.y))return;
    float y=fine.gray(r.ref,r.x*2+.5f,r.y*2+.5f);
    if(fp32)surf2DLayeredwrite(y,surface,r.x*4,r.y,r.ref);
    else surf2DLayeredwrite(__half_as_ushort(__float2half(y)),surface,r.x*2,r.y,r.ref);
}
inline std::vector<std::unique_ptr<Level>> buildLevels(const std::vector<View>& scene,
                                                      const pictures::Pictures& images,int top,bool fp32) {
    std::vector<std::unique_ptr<Level>> pyramid;
    for(int s=0;s<=top;s++) {
        auto l=std::make_unique<Level>(scene,s,fp32);
        Geometry g=l->g;
        if(s==0)firstImage<<<g.blocks(),dim3(32,4)>>>(g,images.raw.get(),images.stride(),l->surface,fp32);
        else reduceImage<<<g.blocks(),dim3(32,4)>>>(g,pyramid.back()->g,l->surface,fp32);
        CUDA(cudaGetLastError());
        pyramid.push_back(std::move(l));
    }
    return pyramid;
}
// Score every positive camera link per image tile. Do not assume that the
// first few cameras in pair.txt cover the same field of view as the rest.
static __global__ void chooseTiles(Geometry g,Field estimate,uchar* out,int cols,int rows,int count,int iter) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=cols*rows*g.m)return;
    int v=i/(cols*rows);
    int x=min(g.w-1,(i%cols)*16+8),y=min(g.h-1,((i/cols)%rows)*8+4);
    const Node& r=g.nodes[v];
    unsigned mask=estimate.views?estimate.views[g.at(v,x,y)]:0;
    float d=estimate.plane?estimate.plane[g.at(v,x,y)].x:0;
    int n=r.lens.count;
    float top[8]={};
    int order[8]={};
    #pragma unroll 1
    for(int k=0;k<n;k++){
        auto& link=r.link[k];
        float weight=1.f/(1.f+k*.23f);
        float votes=0;
        #pragma unroll
        for(int b=0;b<4;b++){
            float f=b==0?.04f:b==1?.17f:b==2?.43f:.72f;
            float rho=r.lens.lo+f*(r.lens.hi-r.lens.lo);
            votes+=g.contains(link.project(x,y,rho))?1.f:0.f;
        }
        float value=weight*(.03f+votes*.25f);
        if(d>0){
            auto h=link.project(x,y,d);
            value*=g.contains(h)?1.2f:.2f;
            if((mask>>k)&1u)value+=.4f;
            if(iter>0)value*=.82f+.36f*float(mix32(3491u*i+97u*k+unsigned(iter)*2931u)&255u)/255.f;
        }
        int slot=k;
        #pragma unroll
        for(int a=0;a<8;a++) {
            if(value>top[a]){
                float old=top[a];top[a]=value;value=old;
                int prev=order[a];order[a]=slot;slot=prev;
            }
        }
    }
    for(int j=0;j<count;j++)out[i*count+j]=uchar(j<n?order[j]:255);
}
struct Choices {
    Buffer<uchar> pairs;
    Tiles t;
    explicit Choices(Geometry g,int count) {
        int w=up(g.w,16),h=up(g.h,8);
        pairs.reset(size_t(w)*h*g.m*count);
        t={pairs.get(),w,h,count};
    }
    Tiles update(Geometry g,Field estimate,int iter){
        int n=t.rows*t.cols*g.m;
        chooseTiles<<<up(n,128),128>>>(g,estimate,pairs.get(),t.cols,t.rows,t.count,iter);
        return t;
    }
};
}
