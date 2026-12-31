#pragma once
#include "spectrum.cuh"
namespace idpe::focus {
// Gather all depths of a single aperture using a CUDA block. Retain a
// compact row (center log score, multiplicative neighbor evidence). The
// second component is 1 when a neighbor makes no observation.
template<int Threads> struct BlockOps {
    float scratch[2][Threads/32];
    FD float total(float x,int slot=0){
        int lane=threadIdx.x&31,warp=threadIdx.x/32;
        float z=sum(x);
        __syncthreads();
        if(lane==0)scratch[slot][warp]=z;
        __syncthreads();
        float v=0;
        #pragma unroll
        for(int j=0;j<Threads/32;j++)v+=scratch[slot][j];
        return v;
    }
    FD float maximum(float x){
        int lane=threadIdx.x&31,warp=threadIdx.x/32;
        float z=high(x);
        __syncthreads();
        if(lane==0)scratch[0][warp]=z;
        __syncthreads();
        float v=scratch[0][0];
        #pragma unroll
        for(int j=1;j<Threads/32;j++)v=fmaxf(v,scratch[0][j]);
        return v;
    }
};
template<class T> FD T pack(float a,float b);
template<> FD float2 pack(float a,float b){return {a,b};}
template<> FD half2 pack(float a,float b){return __floats2half2_rn(a,b);}
FD float2 unpack(float2 v){return v;}
FD float2 unpack(half2 v){return __half22float2(v);}
template<int Bins,int Threads,class T>
__global__ void traces(const __grid_constant__ Rig rig,Grid grid,Controls cfg,int start,T* __restrict__ table){
    constexpr int slots=Bins/Threads;
    static_assert(Bins%Threads==0 && Threads%32==0);
    __shared__ BlockOps<Threads> op;
    int i=start+blockIdx.x;
    int ref=grid.ref(i),l=cfg.search;
    float x=grid.x(i),y=grid.y(i);
    const auto& eye=rig.eyes[ref];
    float step=(eye.hi-eye.lo)/Bins;
    const int views=min(cfg.views,eye.count);
    Pattern pattern;pattern.init(rig,ref,x,y,l);
    float v[slots]{},count[slots]{};
    const bool relative=cfg.evidence==2 || cfg.evidence==4;
    #pragma unroll 1
    for(int j=0;j<views;j++){
        const auto& cam=eye.pair[j];
        const auto base=line(x,y,cam.a,cam.b,cam.c);
        float a[slots],n=0,den=0;
        #pragma unroll
        for(int q=0;q<slots;q++){
            float r=eye.lo+step*(q*Threads+threadIdx.x+.5f);
            auto h=plus(base,cam.t,r);
            a[q]=-1;
            if(!cam.legal(h,r)||!rig.contains(xy(h),1.5f*(1<<l)))continue;
            auto obs=pattern.moments(rig,cam,h,l);
            float score=9*obs.x;
            if(cfg.evidence<=2){
                float ratio=logf((obs.z+2)/(pattern.dev+2));
                float loss=logf((1+sq(obs.y/17))*(1+sq(ratio/.62f)));
                score=5*obs.x-1.5f*fminf(8,loss);
            }
            count[q]+=1;
            if(relative){
                a[q]=expf(score);den+=a[q];n+=1;
            }else v[q]+=score;
        }
        if(relative){
            float size=op.total(n,0);
            if(size<8)continue;
            float weight=.8f*size/op.total(den,1);
            #pragma unroll
            for(int q=0;q<slots;q++)if(a[q]>=0)v[q]+=logf(.2f+weight*a[q]);
        }
    }
    float maxv=-60000,legal=0;
    #pragma unroll
    for(int q=0;q<slots;q++){
        if(!relative)v[q]/=fmaxf(1,count[q]);
        if(count[q]>0){maxv=fmaxf(maxv,v[q]);legal+=1;}
    }
    float peak=op.maximum(maxv);
    float den=0;
    #pragma unroll
    for(int q=0;q<slots;q++)if(count[q]>0)den+=expf(v[q]-peak);
    float n=op.total(legal),norm=op.total(den,1);
    float factor=cfg.common*n/fmaxf(norm,1.e-15f);
    #pragma unroll
    for(int q=0;q<slots;q++){
        bool ok=count[q]>0;
        float m=ok?1-cfg.common+factor*expf(v[q]-peak):1.f;
        table[size_t(blockIdx.x)*Bins+q*Threads+threadIdx.x]=pack<T>(ok?v[q]:-60000,m);
    }
}
// Integrate the two opposite observations over integer plane slopes. The
// prior is proportional to (1 + h^2/variance)^(-3/2). Only five distinct
// values are needed. Each mass contributes to both slopes if h is nonzero.
struct Arms {
    float w[5],inv;
    FD void init(float variance){
        float norm=0;
        #pragma unroll
        for(int h=0;h<=4;h++){
            float a=rsqrtf(variance+h*h);
            w[h]=a*a*a;norm+=(h?2:1)*w[h];
        }
        inv=1.f/norm;
    }
    FD float2 evaluate(const float* negative,const float* positive)const{
        float mass=w[0]*negative[0]*positive[0],slope=0;
        #pragma unroll
        for(int h=1;h<=4;h++){
            float right=negative[-h]*positive[h];
            float left=negative[h]*positive[-h];
            mass+=w[h]*(left+right);
            slope+=w[h]*h*(right-left);
        }
        return {mass*inv,slope/mass};
    }
};
// Store the eight spectra with one halo on each side. All threads reading
// one shifted spectrum access consecutive shared-memory banks.
template<int Bins,int Threads,class T>
__global__ void integrate(const __grid_constant__ Rig rig,Grid grid,Controls cfg,int start,
                          const T* __restrict__ table,Bank* out){
    constexpr int slots=Bins/Threads;
    __shared__ float neighbor[8][Bins+8];
    __shared__ float value[Bins];
    __shared__ float2 tilt[Bins];
    int i=start+blockIdx.x;
    int u=i%grid.nx,v=i/grid.nx%grid.ny,t=threadIdx.x,ref=grid.ref(i);
    float x=grid.x(i),y=grid.y(i);
    const Eye& eye=rig.eyes[ref];
    float step=(eye.hi-eye.lo)/Bins;
    const int du[8]={-1,1,0,0,-1,1,-1,1};
    const int dv[8]={0,0,-1,1,-1,1,1,-1};
    int arms=cfg.pool==1?0:cfg.pool==3?4:8;
    #pragma unroll
    for(int j=0;j<8;j++){
        if(j>=arms)break;
        int nx=u+du[j],ny=v+dv[j];
        bool legal=grid.has(nx,ny);
        int b=grid.id(nx,ny,ref)-start;
        if(t<4){
            neighbor[j][t]=1;neighbor[j][Bins+4+t]=1;
        }
        #pragma unroll
        for(int q=0;q<slots;q++){
            int k=t+q*Threads;
            float m=legal?unpack(table[size_t(b)*Bins+k]).y:1.f;
            neighbor[j][k+4]=m;
        }
    }
    __syncthreads();
    #pragma unroll
    for(int q=0;q<slots;q++){
        int k=t+q*Threads,d=k+4;
        float s=unpack(table[size_t(blockIdx.x)*Bins+k]).x;
        float2 slope{};
        if(s> -50000){
            if(cfg.pool==2){
                float factor=1;
                #pragma unroll
                for(int j=0;j<8;j++)factor*=neighbor[j][d];
                s+=logf(factor);
            }
            if(cfg.pool>=3){
                float radius=sq((eye.lo+step*(k+.5f))*grid.pitch/(eye.focal*step));
                Arms prior;prior.init(.15f+radius);
                auto a=prior.evaluate(neighbor[0]+d,neighbor[1]+d);
                auto b=prior.evaluate(neighbor[2]+d,neighbor[3]+d);
                s+=logf(a.x*b.x);
                slope={a.y,b.y};
                if(cfg.pool==4){
                    prior.init(.15f+2*radius);
                    auto c=prior.evaluate(neighbor[4]+d,neighbor[5]+d);
                    auto f=prior.evaluate(neighbor[6]+d,neighbor[7]+d);
                    s+=logf(c.x*f.x);
                    slope={.5f*a.y+.25f*(c.y+f.y),.5f*b.y+.25f*(c.y-f.y)};
                }
            }
        }
        value[k]=s;
        if(cfg.tilt>0)tilt[k]=slope;
    }
    __syncthreads();
    if(t>=32)return;
    // One final warp performs nonmaximum suppression and recovers the
    // original photometric prior. All other lanes may leave the block.
    float response[Bins/32],largest=1;
    #pragma unroll
    for(int j=0;j<Bins/32;j++){
        float s=value[32*j+t];
        response[j]=s;
        if(s> -50000)largest=fmaxf(largest,fabsf(s));
    }
    float factor=.9f/high(largest);
    #pragma unroll
    for(int j=0;j<Bins/32;j++)response[j]=response[j]> -50000?response[j]*factor:-2;
    Pattern pattern;pattern.init(rig,ref,x,y,cfg.search);
    int history[maxima];
    #pragma unroll
    for(int m=0;m<maxima;m++){
        float best=-2;int index=-1;
        #pragma unroll
        for(int j=0;j<Bins/32;j++){
            int d=32*j+t;
            bool allowed=true;
            #pragma unroll
            for(int a=0;a<m;a++)if(abs(d-history[a])<=2)allowed=false;
            if(allowed && response[j]>best){index=d;best=response[j];}
        }
        float peak=high(best);
        int k=__reduce_min_sync(full,(best==peak&&index>=0)?index:0x7fffffff);
        int bin=k==0x7fffffff?0:k;
        history[m]=bin;
        float left=scoreAt(response,bin-1),right=scoreAt(response,bin+1);
        float curvature=peak-.5f*(left+right);
        float sub=curvature>1.e-4f?clamp(.25f*(right-left)/curvature,-.5f,.5f):0.f;
        Chart a{};
        if(m<cfg.peaks && peak>-1){
            a.p={eye.lo+step*(bin+.5f+sub),0,0};
            if(cfg.tilt>0){
                float2 g=tilt[bin];
                float scale=step*cfg.tilt/grid.pitch;
                float3 p={a.p.x,g.x*scale,g.y*scale};
                if(eye.inside(p))a.p=p;
            }
            a.score=originalPrior(rig,eye,pattern,x,y,eye.lo+step*(bin+.5f),min(cfg.views,eye.count),cfg.search);
            a.confidence=clamp(curvature,0,1);a.step=step;a.contrast=pattern.dev;
        }
        if(!t)out[i].c[m]=a;
    }
}
template<int Bins,class T>
inline void blocks(Rig rig,Grid grid,Bank* out,Controls cfg,Clock& timer){
    constexpr int threads=Bins<128?Bins:128;
    size_t sites=grid.nx*grid.ny;
    // Use complete images as slabs. Neighboring rays never cross cameras.
    int group=cfg.slab>0?cfg.slab:int((size_t(2)<<30)/(sites*Bins*sizeof(T)));
    group=std::max(1,std::min(grid.m,group));
    Buffer<T> table(sites*group*Bins);
    std::cout<<"aperture_bytes "<<table.size()*sizeof(T)<<" batch "<<group<<std::endl;
    for(int j=0;j<grid.m;j+=group){
        int count=int(sites)*std::min(group,grid.m-j);
        traces<Bins,threads><<<count,threads>>>(rig,grid,cfg,j*sites,table.get());
        timer.mark("traces",cfg.search);
        integrate<Bins,threads><<<count,threads>>>(rig,grid,cfg,j*sites,table.get(),out);
        timer.mark("stack",cfg.search);
    }
}
template<class T>
inline void stack(Rig rig,Grid grid,Bank* out,Controls cfg,Clock& timer){
    switch(cfg.bins){
        case 64:blocks<64,T>(rig,grid,out,cfg,timer);break;
        case 128:blocks<128,T>(rig,grid,out,cfg,timer);break;
        case 256:blocks<256,T>(rig,grid,out,cfg,timer);break;
        case 512:blocks<512,T>(rig,grid,out,cfg,timer);break;
        default:throw std::invalid_argument("unsupported stack bins");
    }
}
}
