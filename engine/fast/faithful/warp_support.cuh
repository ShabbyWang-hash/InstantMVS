// Cooperative DPE support generation. Use independent XORWOW streams instead
// of deriving every subsequent sample from the length of the first ray.
// This preserves the proposal laws but changes individual random draws.
#pragma once
#include "fence.cuh"
#include "trial_batch.cuh"
namespace idpe {
__device__ __forceinline__ unsigned long long pixelStream(unsigned long long visit,unsigned i,unsigned stream) {
    // SplitMix64 finalizer to distribute adjacent counter values among seeds.
    unsigned long long z=visit+0x9e3779b97f4a7c15ULL*((static_cast<unsigned long long>(i)<<6)+stream+1);
    z=(z^(z>>30))*0xbf58476d1ce4e5b9ULL;
    z=(z^(z>>27))*0x94d049bb133111ebULL;
    return z^(z>>31);
}
__global__ void initStreams(DataPassHelper* h) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=h->width*h->height) return;
    unsigned long long seed=h->seed ? h->seed:clock64();
    curand_init(pixelStream(seed,i,0),0,0,&h->rand_states_cuda[i]);
}
struct NearestLookup {
    const DataPassHelper* h;
    int w,hh;
    __device__ __forceinline__ short2 operator()(int x,int y) const {
        if(x<6 || y<6 || x>=w-6 || y>=hh-6) return make_short2(-1,-1);
        int i=y*w+x;
        if(h->weak_info_cuda[i]==STRONG) return make_short2(x,y);
        return h->weak_nearest_strong[i];
    }
};
template<int Rot>
__device__ __forceinline__ float2 traceDirection(unsigned lane){
    int dir=lane/Rot; dir+=dir>=4;
    float2 d=make_float2(dir/3-1,dir%3-1);
    NormalizeVec2(&d);
    constexpr float angle=45.f/Rot;
    const float c=cos(angle*M_PI/180.f),s=sin(angle*M_PI/180.f);
    #pragma unroll
    for(int r=0;r<Rot-1;r++) {
        float2 t=make_float2(d.x*c-d.y*s,d.x*s+d.y*c);
        NormalizeVec2(&t);
        if(r<lane%Rot) d=t;
    }
    return d;
}
template<int Rot,bool Joined,typename Lookup>
__device__ __forceinline__ short2 trace(Lookup lookup,int2 p,unsigned lane,bool bounded,curandState& random,
                                          const fence::Map& map,short2 origin) {
    if(lane>=8*Rot)return make_short2(-1,-1);
    float2 d=traceDirection<Rot>(lane);
    constexpr float angle=45.f/Rot;
    const float limit=cos((angle/2.f)*M_PI/180.f);
    const int range=Rot==4?1:3; // floor(20*tan(angle/2))
    #pragma unroll 1
    for(int r=2;r<=MAX_SEARCH_RADIUS;r=min(2*r,r+25)) {
        float x=p.x+d.x*r,y=p.y+d.y*r;
        if(x<0 || y<0 || x>=lookup.w || y>=lookup.hh) break;
        #pragma unroll 1
        for(int j=0;j<(range==1?1:4);j++) {
            int dx=0,dy=0;
            if constexpr(Rot==2){
                unsigned sx=curand(&random),ax=curand(&random);
                unsigned sy=curand(&random),ay=curand(&random);
                // Upstream multiplies by an unsigned curand result.
                dx=((sx&1)?-ax:ax)%range;dy=((sy&1)?-ay:ay)%range;
            }
            float2 t=make_float2(d.x*20+dx,d.y*20+dy);
            NormalizeVec2(&t);
            short2 q=lookup(int(p.x+t.x*r),int(p.y+t.y*r));
            if(q.x<0)continue;
            float2 delta=make_float2(q.x-p.x,q.y-p.y);
            NormalizeVec2(&delta);
            if(Vec2DotVec2(delta,d)>limit) {
                if(!bounded)return q;
                if constexpr(Joined){
                    if(!map.hit(origin,map.get(q,lookup.h)))return q;
                }else if(!BresenhamLine(p,make_int2(q.x,q.y),lookup.h))return q;
            }
        }
    }
    return make_short2(-1,-1);
}
template<int Rot>
__device__ __forceinline__ short2 fromBoundary(NearestLookup lookup,int2 p,int idx,int label,int lane) {
    if(label<=0 || lane>=8*Rot) return make_short2(-1,-1);
    // In the released bound-direction formula, min(1,max(2*Rot-1,x))
    // equals one, including when both spans are empty.
    int k=2*(lane/(2*Rot))+(lane%(2*Rot)==2*Rot-1);
    int times=(k&1)?1:2*Rot-1;
    int step=(k&1)?1:1+lane%(2*Rot);
    int dx=k<2?0:(k&1)?1:-1;
    int dy=k<2?((k&1)?1:-1):k<4?0:(k==5 || k==6)?1:-1;
    short2 q=lookup.h->label_boundary_cuda[idx*8+k];
    float span=0;
    if(q.x>=0) {
        int x=q.x-p.x,y=q.y-p.y;
        span=sqrt(double(x*x+y*y));
        if(k>=4)span/=sqrt(2.);
    }
    int r=step*max(1,int(double(span)/(times+1)));
    q=lookup(p.x+r*dx,p.y+r*dy);
    if(q.x>=0){
        int other=lookup.h->label_cuda[q.y*lookup.w+q.x];
        if(!other || other==label)return q;
    }
    return make_short2(-1,-1);
}
struct SupportPool {
    short2 points[64];
    float3 xyz[64],normal[64];
    __device__ __forceinline__ int append(short2 q,int start) {
        unsigned bits=__ballot_sync(~0u,q.x>=0);
        unsigned before=(1u<<threadIdx.x)-1;
        if(q.x>=0)points[start+__popc(bits&before)]=q;
        return start+__popc(bits);
    }
};
struct Observation {
    float x,y,z;
    __device__ __forceinline__ void load(SupportPool& pool,int slot,const DataPassHelper* h,bool useNormal) {
        short2 q=pool.points[slot];
        const auto& c=h->cameras_cuda[0];
        auto a=h->plane_hypotheses_cuda[q.y*h->width+q.x];
        x=(q.x-c.K[2])/c.K[0]; y=(q.y-c.K[5])/c.K[4]; z=a.w;
        float coord[3];
        Get3DPoint(c,q,z,coord);
        pool.xyz[slot]=make_float3(coord[0],coord[1],coord[2]);
        if(useNormal){
            float4 n=TransformNormal2RefCam(c,a);
            pool.normal[slot]=make_float3(n.x,n.y,n.z);
        }
    }
    __device__ __forceinline__ float residual(float4 a)const {
        return fabsf(-a.w/(a.x*x+a.y*y+a.z)-z);
    }
};
__device__ __forceinline__ float4 triangle(float3 A,float3 B,float3 C) {
    float x=A.x-C.x,y=A.y-C.y,z=A.z-C.z;
    float l=B.x-C.x,m=B.y-C.y,n=B.z-C.z;
    float4 a=make_float4(y*n-m*z,-(x*n-l*z),x*m-l*y,0.f);
    if(a.x==0 && a.y==0 && a.z==0) return a;
    NormalizeVec3(&a);
    a.w=-(a.x*A.x+a.y*A.y+a.z*A.z);
    return a;
}
__device__ __forceinline__ bool nonzeroPlane(float4 a){
    return !(a.x==0 && a.y==0 && a.z==0) && !isnan(a.x) && !isnan(a.y) && !isnan(a.z);
}
__device__ __forceinline__ int countBelow(float x,float y,float limit){
    unsigned a=__ballot_sync(~0u,x<limit),b=__ballot_sync(~0u,y<limit);
    return __popc(a)+__popc(b);
}
// Select the smallest nonnegative residual, with original support order for ties.
__device__ __forceinline__ int popResidual(float& x,float& y,float& minimum) {
    unsigned t=__reduce_min_sync(~0u,__float_as_uint(fminf(x,y)));
    minimum=__uint_as_float(t);
    unsigned a=__ballot_sync(~0u,x==minimum);
    unsigned b=__ballot_sync(~0u,y==minimum);
    int slot=a?__ffs(a)-1:32+__ffs(b)-1;
    if(threadIdx.x==slot)x=FLT_MAX;
    if(threadIdx.x+32==slot)y=FLT_MAX;
    return slot;
}
__device__ __forceinline__ float4 broadcastPlane(float4 a,int lane) {
    return make_float4(__shfl_sync(~0u,a.x,lane),__shfl_sync(~0u,a.y,lane),
                       __shfl_sync(~0u,a.z,lane),__shfl_sync(~0u,a.w,lane));
}
#ifdef IDPE_TRIAL_DEBUG
}
#include "compare_trials.cuh"
namespace idpe {
#endif
template<int Rot,bool Joined=false,int Warps=4,bool Panel=false,bool Parallel=false>
__global__ void __launch_bounds__(32*Warps) groupNeighbours(DataPassHelper* h,fence::Map map={},
                           const short2* rays=nullptr,int offset=0,int count=0,int parallelMin=0){
    __shared__ Observation input[Warps][Parallel?64:1];
    __shared__ short2 endpoints[Warps][Joined?64:1];
    __shared__ SupportPool shared[Warps];
    auto& pool=shared[threadIdx.y];
    int idx=blockIdx.x*Warps+threadIdx.y;
    if constexpr(Panel){
        if(idx>=count)return;
        idx+=offset;
    }
    unsigned lane=threadIdx.x;
    int w=h->width,hh=h->height;
    if(idx>=w*hh || h->weak_info_cuda[idx]!=WEAK)return;
    const auto& cam=h->cameras_cuda[0];
    const auto *par=h->params;
    int2 p=make_int2(idx%w,idx/w);
    curandState rng;
    auto seed=h->seed?h->seed:clock64();
    curand_init(pixelStream(seed,idx,lane+1),0,0,&rng);
    bool bounded=false;
    if(lane==0) {
        float draw=curand_uniform(&h->rand_states_cuda[idx])-FLT_EPSILON;
        float prior=h->complex_cuda[idx];
        bounded=draw>=prior;
        if(bounded) h->complex_cuda[idx]=max(.99f,prior);
        h->weak_reliable_cuda[idx]=0;
    }
    bounded=__shfl_sync(~0u,int(bounded),0);
    int label=h->label_cuda[idx];
    bool compareNormal=bounded && par->geom_consistency;
    auto out=h->neighbours_cuda+NEIGHBOUR_NUM*idx;
    if(lane<9)out[lane]=lane==0?make_short2(p.x,p.y):make_short2(-1,-1);
    NearestLookup lookup{h,w,hh};
    short2 origin{};
    if constexpr(Joined)origin=map.get(p,h);
    short2 radial;
    if constexpr(Panel)radial=rays[(idx-offset)*32+lane];
    else radial=trace<Rot,Joined>(lookup,p,lane,bounded,rng,map,origin);
    int n=pool.append(radial,0);
    n=pool.append(fromBoundary<Rot>(lookup,p,idx,label,lane),n);
    __syncwarp();
    if(n<6)return;
    auto* low=endpoints[threadIdx.y];
    if constexpr(Joined) {
        if(lane<n)low[lane]=map.get(pool.points[lane],h);
        if(lane+32<n)low[lane+32]=map.get(pool.points[lane+32],h);
    }
    Observation a{},b{};
    if(lane<n)a.load(pool,lane,h,compareNormal);
    if(lane+32<n)b.load(pool,lane+32,h,compareNormal);
    if constexpr(Parallel){
        if(lane<n)input[threadIdx.y][lane]=a;
        if(lane+32<n)input[threadIdx.y][lane+32]=b;
    }
    Observation center{(p.x-cam.K[2])/cam.K[0],(p.y-cam.K[5])/cam.K[4],h->plane_hypotheses_cuda[idx].w};
    __syncwarp();
    float limit=par->ransac_threshold*(par->depth_max-par->depth_min);
    float threshold=limit,lowest=FLT_MAX;
    float4 best{};
    bool requireTriangle=!(bounded && label>0),requireNormal=false,found=false;
    int maxCount=3,left=50;
    // Speculatively test up to 32 candidate triples. The adaptive threshold,
    // triangle gate and tie-break are applied in serial trial order.
    #pragma unroll 1
    for(int chunk=0;chunk<200 && left>0;chunk+=32) {
        int u=curand(&rng)%n,v=curand(&rng)%n,t=curand(&rng)%n;
        bool valid=chunk+lane<200 && u!=v && u!=t && v!=t;
        auto U=pool.points[u],V=pool.points[v],T=pool.points[t];
        bool inside=valid && PointinTriangle(U,V,T,p);
        valid&=inside || !requireTriangle;
        bool agree=false;
        if(compareNormal && valid) {
            auto A=pool.normal[u],B=pool.normal[v],C=pool.normal[t];
            agree=!(Vec3DotVec3(A,B)<.8660254 || Vec3DotVec3(A,C)<.8660254 || Vec3DotVec3(B,C)<.8660254);
            valid&=agree || !requireNormal;
        }
        if(valid && bounded){
            if constexpr(Joined){
                auto f=low[u],g=low[v],j=low[t];
                valid=!(map.hit(f,g) || map.hit(g,j) || map.hit(j,f));
            }else valid=!(BresenhamLine(U,V,h) || BresenhamLine(V,T,h) || BresenhamLine(T,U,h));
        }
        float4 tri=valid?triangle(pool.xyz[u],pool.xyz[v],pool.xyz[t]):float4{};
        unsigned trials=__ballot_sync(~0u,valid);
        unsigned triangleMask=__ballot_sync(~0u,inside),normalMask=__ballot_sync(~0u,agree);
        // Once the adaptive cutoff reaches 0.05 it is constant for the
        // rest of the visit. Count a full set of trials concurrently.
        if constexpr(Parallel){
            if(threshold<=.05 && __popc(trials)>=parallelMin && left>=parallelMin){
                bool nonzero=valid && nonzeroPlane(tri);
                int hits=0;
                if(nonzero){
                    auto* points=input[threadIdx.y];
                    #pragma unroll 4
                    for(int i=0;i<n;i++)hits+=points[i].residual(tri)<threshold;
                }
                trial_batch::State st{maxCount,left,lowest,requireTriangle,requireNormal};
                int choice=trial_batch::advance(st,trials,triangleMask,normalMask,hits,
                                               nonzero?center.residual(tri):FLT_MAX);
#ifdef IDPE_TRIAL_DEBUG
                trial_diagnostic::compare({maxCount,left,lowest,requireTriangle,requireNormal},st,choice,
                    trials,triangleMask,normalMask,hits,nonzero?center.residual(tri):FLT_MAX,
                    tri,n,center,a,b,threshold);
#endif
                left=st.remaining;maxCount=st.maximum;lowest=st.error;
                requireTriangle=st.containment;requireNormal=st.normals;
                if(choice>=0){best=broadcastPlane(tri,choice);found=true;}
                continue;
            }
        }
        while(trials && left) {
            int slot=__ffs(trials)-1;
            trials&=trials-1;
            left--;
            float4 q=broadcastPlane(tri,slot);
            if(!nonzeroPlane(q))continue;
            float x=lane<n?a.residual(q):FLT_MAX;
            float y=lane+32<n?b.residual(q):FLT_MAX;
            int count=countBelow(x,y,threshold);
            if(count<6 || count<maxCount)continue;
            if(triangleMask&(1u<<slot)){requireTriangle=true;trials&=triangleMask;}
            float error=center.residual(q);
            if(count==maxCount && !(error<lowest))continue;
            best=q;lowest=error;found=true;
            if(count==maxCount)continue;
            if(normalMask&(1u<<slot)){requireNormal=true;trials&=normalMask;}
            maxCount=count;
            if(threshold>.05) {
                float tenth=0.f;
                if(n>=10) {
                    float s=x,r=y;
                    #pragma unroll 2
                    for(int k=0;k<10;k++)popResidual(s,r,tenth);
                }
                if(threshold<tenth) continue;
                threshold=tenth-1e-6;
                maxCount=countBelow(x,y,threshold);
            }
        }
    }
    if(!found)return;
    if(lane==0)h->weak_reliable_cuda[idx]=1;
    float x=lane<n?a.residual(best):FLT_MAX;
    float y=lane+32<n?b.residual(best):FLT_MAX;
    x=x<limit?x:FLT_MAX;y=y<limit?y:FLT_MAX;
    #pragma unroll 1
    for(int k=1;k<=8;k++){
        float value;
        int slot=popResidual(x,y,value);
        if(value==FLT_MAX)break;
        if(lane==0)out[k]=pool.points[slot];
    }
}
}
