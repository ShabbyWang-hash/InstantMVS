// Optional visibility check on the vertices accepted by DPE. Build the
// observation grid from each emitting camera independently. Use only the
// immutable accepted set, so decisions cannot cascade down a surface.
#pragma once
#include "fusion.cuh"
namespace idpe::sight {
struct Evidence {float z;int count;};
struct Entry { Camera camera;const Evidence* grid; };
struct Grid {
    int w,h,pitch,m;
    __host__ __device__ int size()const{return w*h;}
    __host__ __device__ int index(int x,int y)const{return (y/pitch)*w+x/pitch;}
};
struct Stats {
    int far=0,strict=0,near=0,help=0,local=0;
    __host__ __device__ bool reject(int rule)const {
        switch(rule){
        case 1:return far>=1 && !help && local<3;
        case 2:return strict>=1 && !help && local<6;
        case 3:return far>=1 && !near && local<5;
        case 4:return strict>=1 && !near && local<9;
        case 5:return far>help && local<12;
        case 6:return strict>near && local<18;
        case 7:return far>=2 && !near && local<9;
        case 8:return strict>help && strict>=2;
        default:return false;
        }
    }
};
// Match the row-major ablation. When a substantially closer point appears,
// start a new band. Only samples within one percent of the running front
// contribute to its support. No color or normal is invented.
__global__ void summarize(Grid g,Camera camera,const Vertex* vertices,const uchar* ok,Evidence* grid){
    int u=blockIdx.x*32+threadIdx.x,v=blockIdx.y*4+threadIdx.y;
    if(u>=g.w || v>=g.h)return;
    Evidence current{1.e30f,0};
    int x0=u*g.pitch,y0=v*g.pitch,w=camera.width,h=camera.height;
    int x1=min(w,x0+g.pitch),y1=min(h,y0+g.pitch);
    for(int y=y0;y<y1;y++){
        for(int x=x0;x<x1;x++){
            int id=y*w+x;
            if(!ok[id])continue;
            auto pt=vertices[id].p;
            float z=camera.R[6]*pt.x+camera.R[7]*pt.y+camera.R[8]*pt.z+camera.t[2];
            if(z<current.z*.99f)current.count=0;
            current.z=fminf(current.z,z);
            current.count+=z<current.z*1.01f;
        }
    }
    grid[v*g.w+u]=current;
}
__device__ __forceinline__ Stats stats(Grid g,const Entry* table,int owner,float3 point){
    Stats s;
    for(int j=0;j<g.m;j++){
        auto& c=table[j].camera;
        auto q=project(point,c);
        if(!(q.z>0 && q.x>=-.5f && q.x<c.width-.5f && q.y>=-.5f && q.y<c.height-.5f))continue;
        int u=int(q.x+.5f)/g.pitch,v=int(q.y+.5f)/g.pitch;
        auto* tile=table[j].grid;
        int good=0,behind=0,n=0,same=0;
        #pragma unroll
        for(int k=0;k<9;k++){
            int x=u-1+k%3,y=v-1+k/3;
            if(unsigned(x)>=unsigned(g.w) || unsigned(y)>=unsigned(g.h))continue;
            auto t=tile[y*g.w+x];
            if(!t.count)continue;
            n++;behind+=t.z>q.z*1.016f;
            if(fabsf(t.z-q.z)<q.z*.007f){good++;same+=min(4,t.count);}
        }
        if(owner==j)s.local=same;
        else{
            s.help+=good>0;s.near+=good>=3;
            s.far+=behind>=3 && 4*behind>=3*n && !good;
            s.strict+=behind>=6 && behind==n;
        }
    }
    return s;
}
__global__ void visibility(Grid g,const Entry* table,int ref,const Vertex* points,int n,int rule,uchar* ok) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n)ok[i]=!stats(g,table,ref,points[i].p).reject(rule);
}
class Fields {
    Grid g;
    Buffer<Evidence> depth;
    Buffer<Entry> table;
    std::vector<Buffer<Vertex>> perView;
public:
    explicit Fields(const std::vector<View>& scene,int pitch,bool active) {
        if(!active)return;
        int w=scene[0].cam.width,h=scene[0].cam.height,m=scene.size();
        g=Grid{(w+pitch-1)/pitch,(h+pitch-1)/pitch,pitch,m};
        depth.reset(size_t(g.size())*m);
        table.reset(m);
        std::vector<Entry> entries(m);
        perView.resize(m);
        for(int j=0;j<m;j++)entries[j]={scene[j].cam,depth.get()+size_t(g.size())*j};
        table.upload(entries.data());
    }
    void capture(int i,Camera c,const Vertex* sparse,uchar* ok,const Vertex* dense,int n){
        dim3 blocks((g.w+31)/32,(g.h+3)/4);
        summarize<<<blocks,dim3(32,4)>>>(g,c,sparse,ok,depth.get()+size_t(g.size())*i);
        CUDA(cudaGetLastError());
        perView[i].reset(n);
        if(n)CUDA(cudaMemcpyAsync(perView[i].get(),dense,n*sizeof(Vertex),cudaMemcpyDeviceToDevice));
    }
    int count(int i)const{return int(perView[i].size());}
    Vertex* filter(int i,int rule,uchar* ok){
        int n=count(i);
        if(n)visibility<<<(n+255)/256,256>>>(g,table.get(),i,perView[i].get(),n,rule,ok);
        CUDA(cudaGetLastError());
        return perView[i].get();
    }
    void release(int i){perView[i].reset();}
};
}
