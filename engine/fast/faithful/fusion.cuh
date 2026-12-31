// Parallel evaluation of the DPE reference's masked, row-major fusion.
// Geometry follows DPE-MVS 129e653. See LICENSE.
#pragma once
#include "common.h"
#include "continuous.cuh"
namespace idpe {
struct Frame {
    Camera c;
    float4* plane;
    const uchar* state;
    const uchar3* bgr;
    unsigned* owner;
    const uchar* block;
    unsigned* until=nullptr;
    FusionRule rule;
};
struct Partners {
    Frame cam[MAX_IMAGES];  // [0] = reference, [1..count] in pair-file order
    int count;
};
struct Vertex { float3 p; uchar3 bgr; };
struct Vote { unsigned id; float score; };
__device__ __forceinline__ float3 unproject(int x,int y,float d,const Camera& c) {
    float a = d*(x-c.K[2])/c.K[0], b = d*(y-c.K[5])/c.K[4];
    const auto* r=c.R;
    const auto* t=c.t;
    float3 X;
    X.x = r[0]*a+r[3]*b+r[6]*d - (r[0]*t[0]+r[3]*t[1]+r[6]*t[2]);
    X.y = r[1]*a+r[4]*b+r[7]*d - (r[1]*t[0]+r[4]*t[1]+r[7]*t[2]);
    X.z = r[2]*a+r[5]*b+r[8]*d - (r[2]*t[0]+r[5]*t[1]+r[8]*t[2]);
    return X;
}
__device__ __forceinline__ float3 project(float3 X,const Camera& c) {
    const auto* r=c.R; const auto* t=c.t; const auto* k=c.K;
    float a=r[0]*X.x+r[1]*X.y+r[2]*X.z+t[0];
    float b=r[3]*X.x+r[4]*X.y+r[5]*X.z+t[1];
    float d=r[6]*X.x+r[7]*X.y+r[8]*X.z+t[2];
    float z=k[6]*a+k[7]*b+k[8]*d;
    return make_float3((k[0]*a+k[1]*b+k[2]*d)/z,
                       (k[3]*a+k[4]*b+k[5]*d)/z,z);
}
__device__ __forceinline__ int correspond(float3 X,const Camera& c) {
    float3 q=project(X,c);
    int x=int(q.x+.5f),y=int(q.y+.5f);
    return unsigned(x)<unsigned(c.width) && unsigned(y)<unsigned(c.height)
            ? y*c.width+x : -1;
}
__device__ __forceinline__ float consistency(const Frame& r,int u,int v,float4 a,
                                              const Frame& s,int q) {
    float4 b=s.plane[q];
    if(!(b.w>0)) return 0;
    float dot=a.x*b.x+a.y*b.y+a.z*b.z;
    if(r.rule.normal==1.f && dot<.98480f)return 0;
    if(dot<.86602f)return 0;
    float3 X=unproject(q%s.c.width,q/s.c.width,b.w,s.c);
    float3 p=project(X,r.c);
    float dx=u-p.x,dy=v-p.y;
    float re=sqrtf(dx*dx+dy*dy),rd=fabsf(p.z-a.w)/a.w;
    if(r.rule.fraction>0){
        auto query=project(unproject(u,v,a.w,r.c),s.c);
        float d;
        if(surface::intersect(b,s.c,q%s.c.width,q/s.c.width,query.x,query.y,d)){
            float3 t=surface::ray(query.x,query.y,s.c);
            float3 world=make_float3(s.c.c[0]+t.x*d,s.c.c[1]+t.y*d,s.c.c[2]+t.z*d);
            auto exact=project(world,r.c);
            float du=u-exact.x,dv=v-exact.y;
            re+=r.rule.fraction*(sqrtf(du*du+dv*dv)-re);
            rd+=r.rule.fraction*(fabsf(exact.z-a.w)/a.w-rd);
        }
    }
    float angle=acosf(fminf(1.f,dot))/r.rule.normal;
    if(re<2.f && rd<.01f && angle<.174533f)
        return expf(-r.rule.sharpness*(re+200.f*rd+10.f*angle));
    return 0;
}
struct List { unsigned *id, *count; };
__device__ __forceinline__ void append(List list,unsigned id) {
    unsigned active=__activemask();
    int leader=__ffs(active)-1;
    unsigned lane=threadIdx.x%32, base=0;
    if(lane==leader) base=atomicAdd(list.count,__popc(active));
    base=__shfl_sync(active,base,leader);
    list.id[base+__popc(active & ((1u<<lane)-1))]=id;
}
// owner == 0 denotes a pixel already consumed by a prior reference or an
// earlier accepted candidate. UINT_MAX is free. Other values are 1 + linear id.
// Only an independently consistent source can contribute or be consumed.
template<bool Initial>
__global__ void claim(const Partners* table,int n,const unsigned* prev,
                      unsigned* votes,List todo) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n) return;
    unsigned x=Initial ? i : prev[i];
    const Frame& r=table->cam[0];
    if(Initial && (r.owner[x]==0 || (r.block && r.block[x]<128))) return;
    float4 a=r.plane[x];
    if(!(a.w>0)) return;
    int u=x%r.c.width, v=x/r.c.width;
    float3 X=unproject(u,v,a.w,r.c);
    unsigned mask=0;
    unsigned search=Initial ? ((1u<<table->count)-1):votes[x];
    while(search) {
        int j=__ffs(search)-1;
        search &= search-1;
        const Frame& s=table->cam[j+1];
        int q=correspond(X,s.c);
        if(q<0 || atomicAdd(s.owner+q,0u)==0) continue;
        if(Initial && !(consistency(r,u,v,a,s,q)>0)) continue;
        atomicMin(s.owner+q,x+1);
        mask |= 1u<<j;
    }
    if(mask) { votes[x]=mask; append(todo,x); }
}
// Removing votes can raise the mean, but never above the maximum. If no
// individual score reaches even a conservative threshold, no later subset
// can cause acceptance. The remaining supports must still all participate.
__global__ void potential(const Partners* table,int n,unsigned* votes,List todo){
    int x=blockIdx.x*blockDim.x+threadIdx.x;
    if(x>=n)return;
    const Frame& r=table->cam[0];
    if(!r.owner[x] || (r.block && r.block[x]<128))return;
    float4 a=r.plane[x];
    if(!(a.w>0))return;
    int u=x%r.c.width,v=x/r.c.width;
    float3 X=unproject(u,v,a.w,r.c);
    unsigned mask=0;
    float best=0;
    for(int j=0;j<table->count;j++){
        const Frame& s=table->cam[j+1];
        int q=correspond(X,s.c);
        if(q<0 || !s.owner[q])continue;
        float vote=consistency(r,u,v,a,s,q);
        if(vote>0){mask|=1u<<j;best=fmaxf(best,vote);}
    }
    // A 1e-4 safety margin covers rounding for up to 31 nonnegative terms.
    if(best>=(r.state[x]==WEAK?.4499f:.2999f)){
        votes[x]=mask;append(todo,x);
    }
}
__global__ void reuseClaims(const Partners* table,int n,const unsigned* ids,unsigned* votes){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    unsigned x=ids[i];
    const Frame& r=table->cam[0];
    float3 X=unproject(x%r.c.width,x/r.c.width,r.plane[x].w,r.c);
    unsigned mask=votes[x];
    for(unsigned bits=mask;bits;bits&=bits-1){
        int k=__ffs(bits);
        const Frame& s=table->cam[k];
        int q=correspond(X,s.c);
        if(q<0 || atomicMin(s.owner+q,x+1)==0) mask&=~(1u<<(k-1));
    }
    votes[x]=mask;
}
// A candidate may resolve once it is first on *every* remaining source.
// Later candidates that share a source wait, including when this one fails.
// Thus the committed set at each step commutes in the reference's serial order.
__global__ void resolve(const Partners* table,int n,const unsigned* cur,
                        const unsigned* votes,List retry,uchar* accept,Vertex* out) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n) return;
    unsigned x=cur[i];
    const Frame& r=table->cam[0];
    float4 a=r.plane[x];
    int u=x%r.c.width, v=x/r.c.width;
    float3 X=unproject(u,v,a.w,r.c);
    unsigned mask=votes[x];
    if(!mask)return;
    int k=__popc(mask);
    float strength=0;
    uchar3 color=r.bgr[x];
    int red=color.z, green=color.y, blue=color.x;
    for(unsigned bits=mask;bits;bits&=bits-1) {
        const Frame& s=table->cam[__ffs(bits)];
        int q=correspond(X,s.c);
        if(q<0 || atomicAdd(s.owner+q,0u)!=x+1) { append(retry,x); return; }
        strength+=consistency(r,u,v,a,s,q);
        color=s.bgr[q];
        blue+=color.x; green+=color.y; red+=color.z;
    }
    bool take = strength > (r.state[x]==WEAK?.45f:.3f)*k;
    if(take) {
        accept[x]=1;
        out[x]={X,make_uchar3(blue/(k+1),green/(k+1),red/(k+1))};
    }
    // No id can become first by observing another id change to zero or FREE.
    for(unsigned bits=mask;bits;bits&=bits-1) {
        const Frame& s=table->cam[__ffs(bits)];
        int q=correspond(X,s.c);
        atomicExch(s.owner+q,take ? 0u : ~0u);
    }
}
struct FusionRounds { unsigned first; int rounds; };
inline FusionRounds collectCandidates(Partners* partners,int n,Buffer<unsigned>& cur,Buffer<unsigned>& other,
        unsigned* votes,Buffer<unsigned>& count,uchar* ok,Vertex* sparse,bool prune){
    count.fill();
    if(prune)potential<<<(n+255)/256,256>>>(partners,n,votes,{cur.get(),count.get()});
    else claim<true><<<(n+255)/256,256>>>(partners,n,nullptr,votes,{cur.get(),count.get()});
    unsigned active=count.scalar(),first=active;
    int rounds=0;
    while(active){
        rounds++;
        count.fill();
        if(prune)reuseClaims<<<(active+255)/256,256>>>(partners,active,cur.get(),votes);
        resolve<<<(active+255)/256,256>>>(partners,active,cur.get(),votes,{other.get(),count.get()},ok,sparse);
        auto left=count.scalar();
        if(!left)break;
        if(left>=active)throw std::runtime_error("Fusion did not make progress");
        if(prune){
            active=left;
            std::swap(other,cur);
        }else{
            count.fill();
            claim<false><<<(left+255)/256,256>>>(partners,left,other.get(),votes,{cur.get(),count.get()});
            active=count.scalar();
        }
    }
    return {first,rounds};
}
__global__ void pack(const Vertex* v,uchar* bytes,int n) {
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n) return;
    uchar* d=bytes+15ull*i;
    Vertex t=v[i];
    const auto* xyz=reinterpret_cast<const uchar*>(&t.p);
    #pragma unroll
    for(int j=0;j<12;++j) d[j]=xyz[j];
    d[12]=t.bgr.x; d[13]=t.bgr.y; d[14]=t.bgr.z;
}
}
