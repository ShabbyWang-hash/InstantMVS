// Summarize all proposed surfaces on the same uniform ray sample. Unlike
// sequential RANSAC inlier accounting the observations here are immutable.
#pragma once
#include "envelope.h"
#include "photos.cuh"
namespace idpe::adaptive::envelope {
struct Model {
    Support evidence;
    float confidence;
    float3 median,width;
    GD float likelihood(float3 color)const{
        return confidence*affinity(color,median,width);
    }
};
struct Sample {
    float4 observation; // world position, confidence
    float4 color;       // Y Cb Cr, inverse depth
};
constexpr int threads=128;
constexpr int span=131072;
struct Sums {float t[9];};
__global__ void collect(Geometry g,const Measure* ties,PlanarColor src,Sample* out,int n,unsigned seed){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    int id=__umulhi(mix32(unsigned(i)^seed),unsigned(g.size()));
    auto m=ties[id];
    out[i]={};
    if(!m.mask || m.strength<=.17f)return;
    Ray r{g,id%g.w,(id/g.w)%g.h,id/g.n()};
    if(!r.lens().inside(m.rho))return;
    float weight=fminf(1.f,m.strength)*(__popc(m.mask)>1?1.f:.55f);
    out[i]={coeff(r.lens().point(r.x,r.y,m.rho),weight),coeff(src(g,r.ref,r.x,r.y),m.rho)};
}
__global__ void accumulate(const Sample* point,int count,const Surface* planes,
                           Sums* sums,unsigned* histogram,float tolerance) {
    int k=blockIdx.y,i=blockIdx.x*threads+threadIdx.x;
    auto a=planes[k];
    if(!(a.center.w>0 && a.stats.y>0))return;
    float scale=1.f/a.stats.y;
    float3 axis=normal(a.form);
    float3 u=unit(cross3(axis,fabsf(axis.z)<.85f?upAxis(2):upAxis(1)));
    float3 v=cross3(axis,u);
    float w=0,x=0,y=0,near=0,mass=0,rear=0;
    if(i<count){
        auto obs=point[i];
        w=obs.observation.w;
        if(w>0){
            auto p=normal(obs.observation);
            float e=a.dist(p)*(scale/tolerance);
            float d=fabsf(e);
            mass=d<9.f?w:0;
            rear=e<-4.f?w:0;
            if(d<1.5f){
                near=w;
                auto delta=scale3(minus3(p,normal(a.center)),scale);
                x=dot3(delta,u);y=dot3(delta,v);
                unsigned q=__float2uint_rn(256.f*w);
                float color[3]={obs.color.x,obs.color.y,obs.color.z};
                #pragma unroll
                for(int j=0;j<3;j++){
                    int index=clipped(__float2int_rn(color[j]),256);
                    atomicAdd(histogram+256*(3*k+j)+index,q);
                }
            }
        }
    }
    float items[9]={w,near,mass,rear,near*x,near*y,near*x*x,near*y*y,near*x*y};
    #pragma unroll
    for(int j=0;j<9;j++){
        float value=sum<threads>(items[j]);
        if(threadIdx.x==0)sums[gridDim.x*k+blockIdx.x].t[j]=value;
    }
}
__global__ void solve(Geometry g,const Surface* planes,const Sums* sums,const unsigned* hist,
                      Model* models,int blocks,float regularity){
    int k=blockIdx.x;
    auto a=planes[k];
    int lane=threadIdx.x;
    __shared__ Sums shared[32];
    __shared__ Quantiles color[3];
    if(!(a.center.w>0 && a.stats.y>0)){
        if(!lane)models[k]={};
        return;
    }
    if(lane<3)color[lane]=Quantiles::read(hist+256*(3*k+lane));
    Sums v{};
    for(int b=lane;b<blocks;b+=32){
        auto u=sums[k*blocks+b];
        #pragma unroll
        for(int j=0;j<9;j++)v.t[j]+=u.t[j];
    }
    // The same reduction order for every scene and camera count.
    shared[lane]=v;
    __syncthreads();
    if(lane)return;
    for(int l=1;l<32;l++)
        for(int j=0;j<9;j++)v.t[j]+=shared[l].t[j];
    auto r=v.t;
    float z=1.f/fmaxf(r[1],.0001f);
    float xx=r[6]*z-sqr(r[4]*z),yy=r[7]*z-sqr(r[5]*z),xy=r[8]*z-r[4]*r[5]*z*z;
    float spread=sqrtf(fmaxf(0,xx*yy-xy*xy));
    float avg=0,var=0;
    for(int j=0;j<g.m;j++){
        float h=a.dist(g.nodes[j].lens.center)/a.stats.y;
        float d=h-avg;
        avg+=d/(j+1);
        var+=d*(h-avg);
    }
    Support c{r[0],r[1],r[2],r[3],spread,avg,sqrtf(fmaxf(0,var/g.m))};
    auto width=[](Quantiles q,float add,float lo,float hi){
        return clampf(add+.8f*(q.upper-q.lower),lo,hi);
    };
    auto med=vec(color[0].median,color[1].median,color[2].median);
    auto shade=vec(width(color[0],24,26,64),width(color[1],5,6,15),width(color[2],5,6,15));
    models[k]={c,c.score(regularity),med,shade};
}
struct Storage {
    Buffer<Sample> samples;
    Buffer<Sums> sums;
    Buffer<Model> data;
    Buffer<unsigned> hist;
    void fit(Geometry g,const Surface* planes,const Measure* ties,PlanarColor src,Settings s){
        int n=std::min(span,g.size());
        int blocks=up(n,threads);
        data.reset(s.models);
        samples.reset(n);sums.reset(s.models*blocks);
        hist.reset(s.models*3*256);hist.fill();
        collect<<<blocks,threads>>>(g,ties,src,samples.get(),n,s.seed^0x95171ba3u);
        accumulate<<<dim3(blocks,s.models),threads>>>(samples.get(),n,planes,sums.get(),hist.get(),s.distance);
        solve<<<s.models,32>>>(g,planes,sums.get(),hist.get(),data.get(),blocks,s.clearance);
        CUDA(cudaGetLastError());
        if(s.profile){
            std::vector<Model> all(s.models);data.read(all.data());
            for(int k=0;k<s.models;k++){
                const auto& m=all[k];
                auto a=m.evidence;
                std::cout<<"envelope "<<k<<" confidence "<<m.confidence<<" population "<<a.total<<" near "<<a.close
                         <<" broad "<<a.window<<" beyond "<<a.behind<<" spread "<<a.spread<<" clearance "<<a.clearance
                         <<" scatter "<<a.scatter<<" median "<<m.median.x<<" "<<m.median.y<<" "<<m.median.z
                         <<" width "<<m.width.x<<" "<<m.width.y<<" "<<m.width.z<<"\n";
            }
        }
    }
};
}
