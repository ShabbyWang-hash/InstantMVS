#pragma once
#include "optics.cuh"
namespace idpe::focus {
// One warp probes one calibrated aperture. Adjacent lanes move along
// inverse depth in the same cameras. Only separated modes survive.
struct Pattern {
    float d[9];float inv,dev;
    FD void init(const Rig& rig,int ref,float x,float y,int l){
        float mu=0;int pitch=1<<l;
        #pragma unroll
        for(int k=0;k<9;k++){
            float a=rig.gray(ref,x+pitch*(k%3-1),y+pitch*(k/3-1),l);
            d[k]=a;mu+=a;
        }
        mu/=9;
        float s=0;
        #pragma unroll
        for(int k=0;k<9;k++){d[k]-=mu;s+=d[k]*d[k];}
        inv=rsqrtf(s+9*2.25f);dev=sqrtf(s/9);
    }
    FD float match(const Rig& rig,const Link& src,float3 center,int l)const{
        float sum=0,ss=0,c=0;
        int pitch=1<<l;
        float base=0;
        #pragma unroll
        for(int k=0;k<9;k++){
            auto q=xy(line(pitch*(k%3-1),pitch*(k/3-1),src.a,src.b,center));
            float a=rig.gray(src.other,q.x,q.y,l);
            if(k==0)base=a;
            a-=base;
            sum+=a;ss+=a*a;c+=d[k]*a;
        }
        return c*inv*rsqrtf(fmaxf(0.f,ss-sum*sum/9)+9*2.25f);
    }
};
// A uniformly indexed spectrum permits interpolation without a shared
// cost volume. Neighbor scores live in lanes of this warp.
template<int Slots> FD float scoreAt(const float (&values)[Slots],int index){
    int j=max(0,min(index,Slots*32-1));
    float s=-2;
    #pragma unroll
    for(int b=0;b<Slots;b++)if(j/32==b)s=values[b];
    return __shfl_sync(full,s,j&31);
}
template<int Slots>
__global__ void spectrum(Rig rig,Grid grid,Bank* out,Controls cfg){
    int i=blockIdx.x*blockDim.y+threadIdx.y;
    if(i>=grid.size())return;
    int lane=threadIdx.x;
    int ref=grid.ref(i);
    float x=grid.x(i),y=grid.y(i);
    const Eye& eye=rig.eyes[ref];
    int views=min(eye.count,cfg.views);
    int l=cfg.search;
    Pattern pattern;pattern.init(rig,ref,x,y,l);
    float step=(eye.hi-eye.lo)/(Slots*32);
    float response[Slots];
    #pragma unroll 1
    for(int t=0;t<Slots;t++){
        float r=eye.lo+step*(32*t+lane+.5f);
        float first=-1,second=-1,third=-1,total=0;
        int valid=0;
        #pragma unroll 1
        for(int j=0;j<views;j++){
            const auto& src=eye.pair[j];
            float3 p=src.project(x,y,r);
            if(!src.legal(p,r)||!rig.contains(xy(p),1.5f*(1<<l)))continue;
            float a=pattern.match(rig,src,p,l);
            total+=a;
            float carry=fminf(first,a);first=fmaxf(first,a);
            third=fmaxf(third,fminf(second,carry));second=fmaxf(second,carry);
            valid++;
        }
        // Reward repeated support but allow a source to be occluded.
        if(valid>=2)response[t]=.38f*(first+second)+.15f*(valid==2?second:third)+.09f*total/valid;
        else response[t]=valid?first-.28f:-2.f;
    }
    // Removing only neighboring maxima keeps a second depth available
    // around occluding boundaries and ambiguous periodic texture.
    int history[maxima];
    #pragma unroll
    for(int m=0;m<maxima;m++){
        float value=-2;
        int index=-1;
        #pragma unroll
        for(int j=0;j<Slots;j++){
            int d=32*j+lane;
            bool keep=true;
            #pragma unroll
            for(int u=0;u<m;u++)if(abs(d-history[u])<=2)keep=false;
            if(keep && response[j]>value){index=d;value=response[j];}
        }
        float peak=high(value);
        int k=__reduce_min_sync(full,(value==peak && index>=0)?index:0x7fffffff);
        int bin=k==0x7fffffff?0:k;
        history[m]=bin;
        float left=scoreAt(response,bin-1),right=scoreAt(response,bin+1);
        float curvature=peak-.5f*(left+right);
        float sub=curvature>1.e-4f?clamp(.25f*(right-left)/curvature,-.5f,.5f):0.f;
        Chart q{};
        if(m<cfg.peaks && peak>-1.f){
            q.p={eye.lo+step*(bin+.5f+sub),0,0};
            q.score=peak;q.confidence=clamp(curvature,0,1);
            q.step=step;q.contrast=pattern.dev;
        }
        if(lane==0)out[i].c[m]=q;
    }
}
inline void acquire(Rig rig,Grid grid,Bank* out,Controls cfg){
    dim3 block(32,4);int n=ceilDiv(grid.size(),4);
    switch(cfg.bins){
        case 64:spectrum<2><<<n,block>>>(rig,grid,out,cfg);break;
        case 128:spectrum<4><<<n,block>>>(rig,grid,out,cfg);break;
        case 256:spectrum<8><<<n,block>>>(rig,grid,out,cfg);break;
        case 512:spectrum<16><<<n,block>>>(rig,grid,out,cfg);break;
        default:throw std::invalid_argument("unsupported depth count");
    }
    CUDA(cudaGetLastError());
}
}
