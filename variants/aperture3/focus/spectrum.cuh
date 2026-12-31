#pragma once
#include "optics.cuh"
namespace idpe::focus {
// One warp probes one calibrated aperture. Adjacent lanes move along
// inverse depth in the same cameras. Only separated modes survive.
struct Pattern {
    float d[9];float inv,dev,mean;
    FD void init(const Rig& rig,int ref,float x,float y,int l){
        float mu=0;int pitch=1<<l;
        #pragma unroll
        for(int k=0;k<9;k++){
            float a=rig.gray(ref,x+pitch*(k%3-1),y+pitch*(k/3-1),l);
            d[k]=a;mu+=a;
        }
        mu/=9;mean=mu;
        float s=0;
        #pragma unroll
        for(int k=0;k<9;k++){d[k]-=mu;s+=d[k]*d[k];}
        inv=rsqrtf(s+9*2.25f);dev=sqrtf(s/9);
    }
    FD float3 moments(const Rig& rig,const Link& src,float3 center,int l)const{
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
        float var=fmaxf(0.f,ss-sum*sum/9);
        return {c*inv*rsqrtf(var+9*2.25f),base+sum/9-mean,sqrtf(var/9)};
    }
    FD float match(const Rig& rig,const Link& src,float3 center,int l)const{
        return moments(rig,src,center,l).x;
    }
};
// Compute the response over one whole aperture without writing a volume.
// With the relative rule all lanes complete the same view before proceeding.
// Each lane keeps its part of the spectrum locally.
template<int Slots>
FD void evidence(const Rig& rig,const Eye& eye,const Pattern& pattern,float x,float y,float step,
                 int views,int l,int mode,float (&response)[Slots]){
    const int lane=threadIdx.x;
    const bool relative=mode==2 || mode==4;
    float count[Slots]{};
    #pragma unroll
    for(int t=0;t<Slots;t++)response[t]=0;
    #pragma unroll 1
    for(int j=0;j<views;j++){
        const auto& src=eye.pair[j];
        const float3 base=line(x,y,src.a,src.b,src.c);
        float signal[Slots];
        float den=0,n=0;
        #pragma unroll
        for(int t=0;t<Slots;t++){
            float r=eye.lo+step*(32*t+lane+.5f);
            float3 p=plus(base,src.t,r);
            bool legal=src.legal(p,r) && rig.contains(xy(p),1.5f*(1<<l));
            signal[t]=-1;
            if(!legal)continue;
            auto a=pattern.moments(rig,src,p,l);
            float score=9*a.x;
            if(mode<=2){
                float ratio=logf((a.z+2)/(pattern.dev+2));
                float loss=logf((1+sq(a.y/17))*(1+sq(ratio/.62f)));
                score=5*a.x-1.5f*fminf(8,loss);
            }
            count[t]+=1;
            if(relative){
                signal[t]=expf(score);
                den+=signal[t];n+=1;
            }else response[t]+=score;
        }
        if(relative){
            float norm=sum(den),support=sum(n);
            if(support<8)continue;
            float u=.8f*support/norm;
            #pragma unroll
            for(int t=0;t<Slots;t++)if(signal[t]>=0)response[t]+=logf(.2f+u*signal[t]);
        }
    }
    // A positive scaling common to the whole ray preserves the ranking
    // and interpolated location. Keep -2 as the out-of-aperture sentinel.
    float largest=1;
    #pragma unroll
    for(int t=0;t<Slots;t++){
        if(!relative)response[t]/=fmaxf(count[t],1.f);
        largest=fmaxf(largest,fabsf(response[t]));
    }
    float factor=.9f/high(largest);
    #pragma unroll
    for(int t=0;t<Slots;t++)response[t]=count[t]>0?response[t]*factor:-2;
}

// Re-measure the Focus1 confidence on the selected discrete mode. The
// acquisition choice must not change the meaning of the refinement prior.
FD float originalPrior(const Rig& rig,const Eye& eye,const Pattern& pattern,float x,float y,
                       float r,int views,int l){
    int lane=threadIdx.x;
    float match=-1;
    bool good=false;
    if(lane<views){
        const auto& src=eye.pair[lane];
        auto p=src.project(x,y,r);
        good=src.legal(p,r)&&rig.contains(xy(p),1.5f*(1<<l));
        if(good)match=pattern.match(rig,src,p,l);
    }
    int n=__popc(__ballot_sync(full,good));
    float mean=sum(good?match:0)/max(n,1);
    float first=high(match);
    if(n<2)return n?first-.28f:-2.f;
    unsigned winners=__ballot_sync(full,match==first);
    if(lane==__ffs(winners)-1)match=-1;
    float second=high(match);
    winners=__ballot_sync(full,match==second);
    if(lane==__ffs(winners)-1)match=-1;
    float third=high(match);
    return .38f*(first+second)+.15f*(n==2?second:third)+.09f*mean;
}

// A uniformly indexed spectrum permits interpolation without a shared
// cost volume. Neighbor scores live in lanes of this warp.
template<int Slots> FD float scoreAt(const float (&values)[Slots],int index){
    int j=max(0,min(index,Slots*32-1));
    float s=-2;
    #pragma unroll
    for(int b=0;b<Slots;b++)if(j/32==b)s=values[b];
    return __shfl_sync(full,s,j&31);
}
template<int Slots,bool Relative>
__global__ void spectrum(const __grid_constant__ Rig rig,Grid grid,Bank* out,Controls cfg){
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
    if constexpr(Relative){
        evidence(rig,eye,pattern,x,y,step,views,l,cfg.evidence,response);
    }else{
        #pragma unroll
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
            q.score=peak;
            if constexpr(Relative)q.score=originalPrior(rig,eye,pattern,x,y,eye.lo+step*(bin+.5f),views,l);
            q.confidence=clamp(curvature,0,1);
            q.step=step;q.contrast=pattern.dev;
        }
        if(lane==0)out[i].c[m]=q;
    }
}
template<bool Relative>
inline void launchSpectrum(Rig rig,Grid grid,Bank* out,Controls cfg){
    dim3 block(32,4);int n=ceilDiv(grid.size(),4);
    switch(cfg.bins){
        case 64:spectrum<2,Relative><<<n,block>>>(rig,grid,out,cfg);break;
        case 128:spectrum<4,Relative><<<n,block>>>(rig,grid,out,cfg);break;
        case 256:spectrum<8,Relative><<<n,block>>>(rig,grid,out,cfg);break;
        case 512:spectrum<16,Relative><<<n,block>>>(rig,grid,out,cfg);break;
        default:throw std::invalid_argument("unsupported depth count");
    }
    CUDA(cudaGetLastError());
}
inline void acquire(Rig rig,Grid grid,Bank* out,Controls cfg){
    if(cfg.evidence)launchSpectrum<true>(rig,grid,out,cfg);
    else launchSpectrum<false>(rig,grid,out,cfg);
}
}
