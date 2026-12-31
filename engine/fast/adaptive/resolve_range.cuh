// A factorial comparison at a fixed reference ray. Intercept and orientation
// are crossed before any choice is applied. All warps use immutable inputs.
#pragma once
#include "ncc.cuh"
#include <cub/device/device_radix_sort.cuh>
namespace idpe::adaptive::resolve {
struct Config {
    int mode=0;                 // 1 photo, 2 matched permutation
    int release=0;              // allow later optimization of changed rays
    int levels=7,views=6;       // bit mask for native, half, quarter
    unsigned seed=971;
    void validate(const Settings& s) const {
        if(mode<0 || mode>2 || release<0 || release>1 || levels<1 || levels>7 ||
           views<1 || views>7 || (mode && (!s.models || s.modelLevel!=2 || s.knots ||
           s.imageFloor || s.readStep!=1 || s.support || s.witness || s.challenge)) ||
           (release && !mode))throw std::runtime_error("invalid range comparison");
    }
};
struct Images {
    cudaTextureObject_t tex[3];
    int width,height;
    float unit;
    GD bool inside(float3 h,float rho) const {
        // Links refer to the quarter grid, the eligibility test to native pixels.
        float x=h.x*4+1.5f*h.z,y=h.y*4+1.5f*h.z;
        return h.z*unit>.01f*rho && x>=0 && y>=0 && x<width*h.z && y<height*h.z;
    }
};
GD float sum(float x){
    #pragma unroll
    for(int d=16;d;d>>=1)x+=__shfl_xor_sync(0xffffffffu,x,d);
    return x;
}
struct Tap {
    float x,y,w,v;
    GD void read(Ray r,int index,cudaTextureObject_t image,float mag,float c){
        float a=2*(index%6)-5,b=2*(index/6)-5;
        x=a/mag;y=b/mag;
        v=tex2DLayered<float>(image,(r.x+.5f)*mag+a,(r.y+.5f)*mag+b,r.ref)-c;
        w=__expf(-.02f*sqrtf(a*a+b*b)-fabsf(v)*(1.f/18));
    }
    GD float sample(cudaTextureObject_t image,float mag,int src,float3 h,float c) const {
        return tex2DLayered<float>(image,(h.x/h.z+.5f)*mag,(h.y/h.z+.5f)*mag,src)-c;
    }
};
struct Patch36 {
    Tap a,b;
    float mass,norm,mag;
    cudaTextureObject_t image;
    GD Patch36(Ray r,cudaTextureObject_t im,int level):mag(4>>level),image(im) {
        float c=tex2DLayered<float>(image,(r.x+.5f)*mag,(r.y+.5f)*mag,r.ref);
        a.read(r,threadIdx.x,image,mag,c);
        b={};
        if(threadIdx.x<4)b.read(r,threadIdx.x+32,image,mag,c);
        mass=sum(a.w+b.w);
        float mu=sum(a.w*a.v+b.w*b.v)/mass;
        a.v-=mu;b.v-=mu;
        norm=sum(a.w*a.v*a.v+b.w*b.v*b.v);
    }
    GD float score(Ray r,const Link& link,float rho,float4 tilt) const {
        float4 p=make_float4(rho,rho*(tilt.y/tilt.x),rho*(tilt.z/tilt.x),0);
        Warp h(r,p,link);
        float3 u=h.at(a.x,a.y),v=h.at(b.x,b.y);
        bool ok=move(p,a.x,a.y).x>0 && move(p,b.x,b.y).x>0 && u.z>0 && v.z>0;
        float floor=1.e-5f*mass;
        constexpr float bad=.15f/2.15f;
        if(!__all_sync(0xffffffffu,ok) || norm<floor)return bad;
        float c=a.sample(image,mag,link.other,h.h,0);
        float i=a.sample(image,mag,link.other,u,c),j=0;
        if(threadIdx.x<4)j=b.sample(image,mag,link.other,v,c);
        float mean=sum(a.w*i+b.w*j);
        float var=sum(a.w*i*i+b.w*j*j)-mean*mean/mass;
        float cov=sum(a.w*i*a.v+b.w*j*b.v);
        float cost=clampf(1-cov*rsqrtf(fmaxf(1.e-18f,norm*var)),0,2);
        return var>=floor?.15f/(.15f+cost):bad;
    }
};
constexpr int perCamera=8*2*8*5*4;
GD int stratum(int ref,int valid,float4 f,float4 g,unsigned mask,int label){
    float gap=2*fabsf(f.x-g.x)/(f.x+g.x);
    int band=(gap>.0003f)+(gap>.001f)+(gap>.003f)+(gap>.01f)+(gap>.03f)+(gap>.1f);
    int cost=(f.w>.1f)+(f.w>.25f)+(f.w>.5f)+(f.w>1.f);
    return ((((ref*8+valid)*2+(label>=128))*8+band)*5+cost)*4+min(3,__popc(mask));
}
struct Count {int total,positive,first,applied;};
using Key=unsigned long long;
GD void apply(int id,Field local,Field model,int release){
    float4 p=model.plane[id];
    float rho=local.plane[id].x;
    float t=rho/p.x;
    p.x=rho;p.y*=t;p.z*=t;
    model.plane[id]=p;
    if(release)model.quality[id]=117;
}
// One warp per pixel. The last four lanes of the second tap pass are
// represented by lanes 0..3. No camera reads a plane from a neighboring ray.
__global__ static void compare(Geometry g,Field local,Field model,Images photos,Config cfg,
                                Count* counts,Key* keys,unsigned* ids){
    int id=blockIdx.x*blockDim.y+threadIdx.y;
    if(id>=g.size())return;
    int ref=id/g.n(),x=id%g.w,y=(id%g.n())/g.w;
    if(model.quality[id]!=124){
        if(!threadIdx.x && keys){keys[id]=~Key(0);ids[id]=id;}
        return;
    }
    Ray r{g,x,y,ref};
    float4 f=local.plane[id],p=model.plane[id];
    int n=min(r.lens().count,cfg.views);
    unsigned sources=0;
    for(int j=0;j<n;j++){
        auto& l=r.node().link[j];
        if(photos.inside(l.project(x,y,f.x),f.x) && photos.inside(l.project(x,y,p.x),p.x))sources|=1u<<j;
    }
    float diff=0;
    for(int level=0;level<3;level++){
        if(!(cfg.levels>>level&1) || !sources)continue;
        Patch36 patch(r,photos.tex[level],level);
        for(unsigned active=sources;active;active&=active-1){
            auto& l=r.node().link[__ffs(active)-1];
            float a=patch.score(r,l,p.x,p),b=patch.score(r,l,f.x,p);
            float c=patch.score(r,l,p.x,f),d=patch.score(r,l,f.x,f);
            diff+=(b-a)+(d-c);
        }
    }
    if(threadIdx.x)return;
    int k=stratum(ref,__popc(sources),f,p,local.views[id],local.quality[id]);
    if(counts){
        atomicAdd(&counts[k].total,1);
        if(diff>0)atomicAdd(&counts[k].positive,1);
    }
    if(keys){
        keys[id]=(Key(k)<<32)|mix32(unsigned(id)^cfg.seed);
        ids[id]=id;
    }else if(diff>0)apply(id,local,model,cfg.release);
}
__global__ static void starts(int n,const Key* keys,Count* counts){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n && keys[i]!=~Key(0) && (!i || (keys[i-1]>>32)!=(keys[i]>>32)))
        counts[keys[i]>>32].first=i;
}
__global__ static void permute(int n,const Key* keys,const unsigned* ids,Count* counts,
                                Field local,Field model,int release){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n || keys[i]==~Key(0))return;
    auto& row=counts[keys[i]>>32];
    if(i-row.first<row.positive){
        apply(ids[i],local,model,release);
        atomicAdd(&row.applied,1);
    }
}
inline void choose(Geometry g,Field local,Field model,Config cfg,const std::vector<View>& scene,
                   const std::vector<std::unique_ptr<Level>>& pyramid,float unit,Runtime& time){
    if(g.m>INT_MAX/perCamera)throw std::runtime_error("range group overflow");
    auto graph0=graph(scene,4);
    Buffer<Node> nodes(graph0.size());
    nodes.upload(graph0.data());g.nodes=nodes.get();
    auto full=pyramid[0]->g;
    Images photos{{full.image,pyramid[1]->g.image,pyramid[2]->g.image},full.w,full.h,unit};
    int n=g.size(),sortN=cfg.mode==2?n:0;
    Buffer<Count> counts((sortN || time.profile)?g.m*perCamera:0);
    Buffer<Key> key(sortN),ordered(sortN);
    Buffer<unsigned> id(sortN),sorted(sortN);
    if(counts.size())counts.fill();
    compare<<<up(n,4),dim3(32,4)>>>(g,local,model,photos,cfg,counts.get(),key.get(),id.get());
    time.mark("resolve_range",g.step);
    if(sortN){
        size_t bytes=0;
        CUDA(cub::DeviceRadixSort::SortPairs(nullptr,bytes,key.get(),ordered.get(),id.get(),sorted.get(),n));
        Buffer<uchar> scratch(bytes);
        CUDA(cub::DeviceRadixSort::SortPairs(scratch.get(),bytes,key.get(),ordered.get(),id.get(),sorted.get(),n));
        starts<<<up(n,128),128>>>(n,ordered.get(),counts.get());
        CUDA(cudaGetLastError());
        permute<<<up(n,128),128>>>(n,ordered.get(),sorted.get(),counts.get(),local,model,cfg.release);
        time.mark("resolve_permutation",g.step);
    }
    if(counts.size()){
        std::vector<Count> rows(counts.size());
        counts.read(rows.data());
        int changed=0,total=0,groups=0;
        unsigned long long digest=14695981039346656037ull;
        for(auto c:rows){
            if(sortN && c.positive!=c.applied)throw std::runtime_error("range count mismatch");
            changed+=c.positive;total+=c.total;groups+=c.total>0;
            digest=(digest^unsigned(c.total))*1099511628211ull;
            digest=(digest^unsigned(c.positive))*1099511628211ull;
        }
        std::cout<<"resolve action "<<changed<<" of "<<total<<" groups "<<groups<<" digest "<<digest<<std::endl;
    }
}
}
