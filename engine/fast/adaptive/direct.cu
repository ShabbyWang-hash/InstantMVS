// Alternative parallel ownership rule for the adaptive branch. Original
// ordered DPE fusion remains available as a separate control.
#include <cub/device/device_select.cuh>
#include <cub/iterator/counting_input_iterator.cuh>
#include "tangent.cuh"
#include "pyramid.cuh"
#include "../output/cloud.cuh"
namespace idpe::adaptive {
namespace {
constexpr unsigned suppressed=1u<<31;
struct Pixel {
    int x,y;
    float2 sub;
    GD Pixel(Geometry g,float3 h){
        sub=pixel(h);
        x=clipped(__float2int_rn(sub.x),g.w);
        y=clipped(__float2int_rn(sub.y),g.h);
    }
};
// Each thread reads only the immutable plane field. The output vote mask
// may therefore replace the old photo mask with no inter-camera races.
__global__ void support(Geometry g,Field field,Tiles t,Settings s,float* adjustment) {
    Ray r=threadRay(g);
    if(!g.in(r.x,r.y))return;
    int i=r.id();
    auto cur=field.plane[i];
    auto world=normal(r.lens().toWorld(r.x,r.y,cur));
    unsigned eligible=0;
    bool own=true;
    float total=0,corr=0;
    int n=t.partners?t.count:min(r.lens().count,s.fuseViews);
    for(int a=0;a<n;a++){
        int slot=t.partners?t.at(r.ref,r.x,r.y,a):a;
        if(slot==255)break;
        auto& pair=r.node().link[slot];
        float3 h=pair.project(r.x,r.y,cur.x);
        if(!g.contains(h))continue;
        Pixel sample(g,h);
        int j=g.at(pair.other,sample.x,sample.y);
        float4 src=field.plane[j];
        float rho=src.x+(sample.sub.x-sample.x)*src.y+(sample.sub.y-sample.y)*src.z;
        float err=fabsf(rho*h.z-cur.x)/cur.x;
        if(!(err<s.depthGate))continue;
        float re=pair.roundtrip(r.x,r.y,h,rho);
        if(!(re<s.pixelGate))continue;
        auto remote=normal(g.nodes[pair.other].lens.toWorld(sample.x,sample.y,src));
        float cosine=dot3(remote,world);
        if(!(cosine>s.normalGate))continue;
        float weight=__expf(-1.8f*sqr(re/s.pixelGate)-1.6f*sqr(err/s.depthGate)
                             -clampf((1.f-cosine)/(1.00001f-s.normalGate),0,1));
        eligible|=1u<<slot;total+=weight;
        if(adjustment){
            auto proposal=transport(pair,src,sample.x,sample.y,r.x,r.y);
            if(fabsf(proposal.x-cur.x)<cur.x*s.depthGate)corr+=weight*(proposal.x-cur.x);
        }
        if(s.ownership==1 && pair.other<r.ref)own=false;
        if(s.ownership==2 && (src.w<cur.w || (src.w==cur.w && j<i)))own=false;
        if(s.ownership==3 && mix32(j)<mix32(i))own=false;
    }
    if(adjustment)adjustment[i]=corr/(total+1.f);
    if(__popc(eligible)<s.minViews || total<s.voteGate*__popc(eligible))eligible=0;
    field.views[i]=eligible|(own?0:suppressed);
}
__global__ void neighborhood(Geometry g,Field f,int ref,uchar* use,Settings s){
    int x=blockIdx.x*32+threadIdx.x,y=blockIdx.y*4+threadIdx.y;
    if(!g.in(x,y))return;
    int k=y*g.w+x;int i=ref*g.n()+k;
    auto mask=f.views[i];
    if(!mask || (mask&suppressed)){use[k]=0;return;}
    if(!s.coherence){use[k]=1;return;}
    auto p=f.plane[i];
    int good=0;
    #pragma unroll
    for(int j=0;j<9;j++){
        int dx=j%3-1,dy=j/3-1;
        if(j==4 || !g.in(x+dx,y+dy))continue;
        int b=i+dy*g.w+dx;
        if(!(f.views[b]&~suppressed))continue;
        float rho=move(p,dx,dy).x;
        good+=fabsf(f.plane[b].x-rho)<p.x*s.similar;
    }
    use[k]=good>=s.coherence;
}
struct Colors {
    const uchar* bytes;
    size_t step;
    GD uchar3 read(Geometry g,int k,int x,int y)const{
        pictures::Image img{bytes+k*step,g.w,g.h};
        return img.bgr(x,y);
    }
};
__global__ void emit(Geometry g,Colors colors,Field f,const float* adjust,int ref,
                     const int* list,int count,uchar* dst) {
    constexpr int group=128;
    __shared__ uchar packed[group*15];
    int lane=threadIdx.x;
    int i=blockIdx.x*group+lane;
    if(i<count){
        int index=list[i];
        int x=index%g.w,y=index/g.w;
        int id=ref*g.n()+index;
        auto a=f.plane[id];
        auto& camera=g.nodes[ref];
        float rho=a.x+(adjust?adjust[id]:0.f);
        float3 X=camera.lens.point(x,y,rho);
        auto bgr=colors.read(g,ref,x,y);
        unsigned r=bgr.z,green=bgr.y,b=bgr.x;
        unsigned mask=f.views[id]&~suppressed;
        unsigned n=1;
        for(;mask;mask&=mask-1){
            int k=__ffs(mask)-1;
            const auto& rel=camera.link[k];
            auto h=rel.project(x,y,a.x);
            if(!g.contains(h))continue;
            Pixel p(g,h);
            auto c=colors.read(g,rel.other,p.x,p.y);
            b+=c.x;green+=c.y;r+=c.z;n++;
        }
        uchar* d=packed+lane*15;
        auto raw=reinterpret_cast<const uchar*>(&X);
        #pragma unroll
        for(int j=0;j<12;j++)d[j]=raw[j];
        d[12]=b/n;d[13]=green/n;d[14]=r/n;
    }
    __syncthreads();
    int base=blockIdx.x*group*15;
    #pragma unroll
    for(int j=lane;j<group*15;j+=group){
        if(base+j<count*15)dst[base+j]=packed[j];
    }
}
}
void parallelCloud(const Geometry& g,FieldData& data,pictures::Pictures& images,const std::string& path,
                    Settings s,Runtime& time){
    auto start=Runtime::Clock::now();
    auto f=data.get();
    Buffer<float> delta(s.correction?g.size():0);
    if(s.fuseViews<=8){
        Choices c(g,s.fuseViews);
        auto t=c.update(g,f,0);
        support<<<g.blocks(),dim3(32,4)>>>(g,f,t,s,delta.get());
    }else support<<<g.blocks(),dim3(32,4)>>>(g,f,{},s,delta.get());
    time.mark("votes");
    cloud::Segments output;
    int n=g.n();
    Buffer<uchar> flags(n);
    Buffer<int> list(n),count(1);
    cub::CountingInputIterator<int> sequence(0);
    size_t size=0;
    CUDA(cub::DeviceSelect::Flagged(nullptr,size,sequence,flags.get(),list.get(),count.get(),n));
    Buffer<uchar> storage(size);
    Colors colors{images.raw.get(),images.stride()};
    for(int ref=0;ref<g.m;ref++){
        neighborhood<<<dim3(up(g.w,32),up(g.h,4)),dim3(32,4)>>>(g,f,ref,flags.get(),s);
        CUDA(cub::DeviceSelect::Flagged(storage.get(),size,sequence,flags.get(),list.get(),count.get(),n));
        int points=count.scalar();
        if(points){
            uchar* dst=output.reserve(points);
            emit<<<up(points,128),128>>>(g,colors,f,delta.get(),ref,list.get(),points,dst);
        }
        if(s.profile)std::cout<<"emitted "<<ref<<" "<<points<<"\n";
    }
    CUDA(cudaDeviceSynchronize());
    time.mark("color");
    auto split=Runtime::Clock::now();
    output.write(path,s.writer?s.writer:1,s.threads);
    auto last=Runtime::Clock::now();
    time.mark("ply");
    std::cout<<"points "<<output.count<<" match_fusion_s "<<std::chrono::duration<double>(split-start).count()
             <<" ply_s "<<std::chrono::duration<double>(last-split).count()<<std::endl;
}
}
