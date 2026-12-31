// Refit each proposed surface from its assigned rays. Assignments and the
// earlier local observations stay immutable until all models are fitted.
#pragma once
#include "jet.h"
#include <cub/device/device_radix_sort.cuh>
namespace idpe::adaptive::jet {
constexpr int threads=128;
struct Frame {
    float3 u,v,n,o;
    float iw;
    GD explicit Frame(Surface surf){
        axes(surf,u,v,n);o=normal(surf.center);
        iw=1.f/fmaxf(surf.center.w,1.e-6f);
    }
    GD float2 project(float3 x)const{return make_float2(dot3(x,u)*iw,dot3(x,v)*iw);}
};
__global__ void gather(Geometry g,Field in,Field out,const Surface* models,const Measure* ties,
                       const uchar* group,uchar* dest,float4* obs,Settings s,int cols,int rows){
    int j=threadIdx.x+blockDim.x*blockIdx.x;
    if(j>=cols*rows*g.m)return;
    int i=j/(cols*rows),r=j-i*cols*rows,step=s.jetStride;
    int x=(r%cols)*step+(i%step),y=(r/cols)*step+(i/step)%step;
    dest[j]=0;obs[j]=make_float4(0,0,0,0);
    if(!g.in(x,y))return;
    Ray ray{g,x,y,i};int id=ray.id();
    int k=group[id];
    if(k==0 || out.quality[id]!=124)return;
    Surface m=models[k-1];
    float rho=in.plane[id].x;
    if(s.jetSource==1 || s.jetSource==2){
        auto a=ties[id];
        if(!a.mask || !(a.strength>.12f))return;
        if(s.jetSource==1)rho=a.rho;
    }
    if(s.jetSource==3 && in.quality[id]<128)return;
    if(!ray.lens().inside(rho) || m.center.w<=0.f)return;
    float3 X=ray.lens().point(x,y,rho);
    float h=m.dist(X);
    float width=s.jetWidth*s.distance/out.plane[id].x;
    // Reject very distant intersections that would dominate fourth moments.
    Frame frame(m);
    auto uv=frame.project(minus3(X,frame.o));
    if(!(fabsf(h)<16.f*width && norm2(uv)<64.f))return;
    dest[j]=uchar(k);
    obs[j]=make_float4(uv.x,uv.y,h,width);
}
__global__ void ranges(const uchar* key,int count,int* boundary,int surfaces){
    int k=threadIdx.x;
    if(k>surfaces)return;
    int low=0,high=count;
    while(low<high){
        int m=low+(high-low)/2;
        if(key[m]<=k)low=m+1;
        else high=m;
    }
    boundary[k]=low;
}
// Stable sort and a fixed reduction tree avoid nondeterministic accumulation.
__global__ void assemble(const int* boundary,const float4* obs,const Polynomial* state,
                         Moment* blocks,float width){
    int k=blockIdx.y;
    int start=boundary[k],end=boundary[k+1];
    Moment m{};
    int j=start+blockIdx.x*threads+threadIdx.x;
    if(start+blockIdx.x*threads>=end){
        if(!threadIdx.x)blocks[k*gridDim.x+blockIdx.x]=m;
        return;
    }
    Polynomial p=state[k];
    for(;j<end;j+=threads*gridDim.x){
        auto v=obs[j];
        float r=(p(v.x,v.y)-v.z)/(width*v.w);
        m.add(v.x,v.y,v.z,1.f/(1.f+r*r));
    }
    #pragma unroll
    for(int t=0;t<21;t++){
        float a=sum<threads>(m.m[t]);
        if(!threadIdx.x)blocks[k*gridDim.x+blockIdx.x].m[t]=a;
    }
}
__global__ void solveModel(Polynomial* state,const Moment* sums,int chunks,int rank,float ridge){
    __shared__ Moment total;
    int j=threadIdx.x,k=blockIdx.x;
    if(j<21){
        double s=0;
        for(int i=0;i<chunks;i++)s+=sums[k*chunks+i].m[j];
        total.m[j]=float(s);
    }
    __syncthreads();
    if(!j)state[k]=total.solve(rank,ridge);
}
__global__ void readout(Geometry g,Field out,const Surface* models,const uchar* group,
                        const Polynomial* states,float amount,float trust){
    Ray r=threadRay(g);
    if(!g.in(r.x,r.y) || !amount)return;
    int j=r.id(),k=group[j]-1;
    if(k<0 || out.quality[j]!=124)return;
    Polynomial f=states[k];
    if(!(f.support>0))return;
    #pragma unroll
    for(int l=0;l<6;l++)f.c[l]*=amount;
    Surface m=models[k];Frame frame(m);
    auto& l=r.lens();
    float4 prior=out.plane[j];
    float3 D=l.dir(r.x,r.y);
    float z=1.f/prior.x;
    float2 q=frame.project(minus3(madd(D,z,l.center),frame.o));
    float2 a=frame.project(D);
    if(!(norm2(q)<64.f))return;
    float dz=0;
    if(!f.intersect(q.x,q.y,a.x,a.y,dot3(frame.n,D),trust*z,dz))return;
    float u=q.x+a.x*dz,v=q.y+a.y*dz;
    auto n=madd(frame.u,-f.dx(u,v)*frame.iw,madd(frame.v,-f.dy(u,v)*frame.iw,frame.n));
    float4 p=oriented(l,r.x,r.y,1.f/(z+dz),n);
    if(!legal(r,p))return;
    p.w=prior.w;
    out.plane[j]=p;
}
inline void fit(Geometry g,Field in,Field out,const Surface* planes,const Measure* ties,
                const uchar* group,Settings s,Runtime& time){
    int cols=up(g.w,s.jetStride),rows=up(g.h,s.jetStride);
    int n=cols*rows*g.m;
    Buffer<uchar> key(n),sorted(n);
    Buffer<float4> obs(n),ordered(n);
    Buffer<Polynomial> state(s.models);
    Buffer<int> boundary(s.models+1);
    int chunks=std::max(8,std::min(256,up(n,s.models*threads)));
    Buffer<Moment> sums(chunks*s.models);
    state.fill();
    size_t bytes=0;
    CUDA(cub::DeviceRadixSort::SortPairs(nullptr,bytes,key.get(),sorted.get(),obs.get(),ordered.get(),n,0,7));
    Buffer<uchar> storage(bytes);
    gather<<<up(n,threads),threads>>>(g,in,out,planes,ties,group,key.get(),obs.get(),s,cols,rows);
    CUDA(cudaGetLastError());
    CUDA(cub::DeviceRadixSort::SortPairs(storage.get(),bytes,key.get(),sorted.get(),obs.get(),ordered.get(),n,0,7));
    ranges<<<1,128>>>(sorted.get(),n,boundary.get(),s.models);
    CUDA(cudaGetLastError());
    time.mark("jet_group",g.step);
    for(int it=0;it<s.jetSteps;it++){
        assemble<<<dim3(chunks,s.models),threads>>>(boundary.get(),ordered.get(),state.get(),sums.get(),width(it));
        solveModel<<<s.models,32>>>(state.get(),sums.get(),chunks,s.jet,s.jetRidge);
    }
    CUDA(cudaGetLastError());
    time.mark("jet_fit",g.step);
    readout<<<g.blocks(),dim3(32,4)>>>(g,out,planes,group,state.get(),s.jetAmount,4.f*s.jetWidth*s.distance);
    CUDA(cudaGetLastError());
    time.mark("jet_read",g.step);
    if(s.profile){
        std::vector<Polynomial> fit(s.models);state.read(fit.data());
        std::vector<int> start(s.models+1);boundary.read(start.data());
        for(int i=0;i<s.models;i++){
            auto v=fit[i];
            std::cout<<"jet "<<i<<" samples "<<start[i+1]-start[i]<<" support "<<v.support<<" coef";
            for(float c:v.c)std::cout<<" "<<c;
            std::cout<<'\n';
        }
    }
}
}
