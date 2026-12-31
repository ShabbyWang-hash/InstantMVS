// Ordered fusion with lower and upper bounds on the release's vote sum.
// Include after fusion.cuh. Every reference camera has the same row-major
// ordering as the release. Decisions alone can precede full ownership.
//
// owner[q] = smallest candidate still eligible this round, 0 if used by a
//            preceding reference, ~0u if free.
// until[q] = smallest *accepted* candidate, ~0u if none.
// At completion the latter identifies the exact color contributor.
#pragma once
namespace idpe {
__global__ void claimPending(const Partners* table,const unsigned* ids,int n,unsigned* votes) {
    int z=blockIdx.x*blockDim.x+threadIdx.x;
    if(z>=n)return;
    unsigned x=ids[z];
    const Frame& r=table->cam[0];
    float3 X=unproject(x%r.c.width,x/r.c.width,r.plane[x].w,r.c);
    unsigned mask=votes[x];
    for(unsigned bits=mask;bits;bits&=bits-1){
        int k=__ffs(bits);
        const Frame& s=table->cam[k];
        int q=correspond(X,s.c);
        if(q<0 || s.until[q]<=x)mask&=~(1u<<(k-1));
        else atomicMin(s.owner+q,x+1);
    }
    votes[x]=mask;
}
__global__ void decidePending(const Partners* table,const unsigned* cur,int n,const unsigned* votes,
                              List retry,uchar* accept) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    unsigned x=cur[i],mask=votes[x];
    if(!mask)return;
    const Frame& r=table->cam[0];
    int u=x%r.c.width,v=x/r.c.width;
    float4 a=r.plane[x];
    float3 X=unproject(u,v,a.w,r.c);
    float threshold=r.state[x]==WEAK?.45f:.30f;
    float fixed=0,lo=0,hi=0;
    unsigned sure=0;
    for(unsigned bits=mask;bits;bits&=bits-1){
        int k=__ffs(bits);
        const Frame& s=table->cam[k];
        int q=correspond(X,s.c);
        float v0=consistency(r,u,v,a,s,q);
        // No new claims until this whole kernel is finished. Exactly the
        // minimum id observes its own id. Others see a lower id or ~0u.
        if(atomicCAS(s.owner+q,x+1,~0u)==x+1) {
            fixed+=v0;
            sure|=1u<<(k-1);
        }else{
            lo+=fminf(0.f,v0-threshold);
            hi+=fmaxf(0.f,v0-threshold);
        }
    }
    bool take;
    float cut=threshold*__popc(sure);
    if(sure==mask)take=fixed>cut;
    else if(fixed+lo>cut+.0001f)take=true;
    else if(fixed+hi<cut-.0001f)return;
    else {append(retry,x);return;}
    if(!take)return;
    accept[x]=1;
    for(unsigned bits=mask;bits;bits&=bits-1){
        const Frame& s=table->cam[__ffs(bits)];
        int q=correspond(X,s.c);
        atomicMin(s.until+q,x+1);
    }
}
// All accepted users of a given source agree that its lowest accepted id
// consumes it. Only this id can access its color or change the source mask.
__global__ void paintPending(const Partners* table,int n,const unsigned* votes,
                             const uchar* accept,Vertex* out) {
    unsigned x=blockIdx.x*blockDim.x+threadIdx.x;
    if(x>=n || !accept[x])return;
    const Frame& r=table->cam[0];
    float3 X=unproject(x%r.c.width,x/r.c.width,r.plane[x].w,r.c);
    surface::Estimate estimate;
    uchar3 c=r.bgr[x];
    int b=c.x,g=c.y,red=c.z,k=1;
    for(unsigned bits=votes[x];bits;bits&=bits-1){
        const Frame& s=table->cam[__ffs(bits)];
        int q=correspond(X,s.c);
        if(s.until[q]!=x+1)continue;
        if(r.rule.combine>0){
            auto a=s.plane[q];
            auto Q=unproject(q%s.c.width,q/s.c.width,a.w,s.c);
            estimate.add(r.c,X,a,Q);
        }
        s.owner[q]=0;
        c=s.bgr[q];
        b+=c.x;g+=c.y;red+=c.z;k++;
    }
    if(r.rule.combine>0){
        float z=estimate.depth(r.plane[x].w,r.rule.combine);
        X=unproject(x%r.c.width,x/r.c.width,z,r.c);
    }
    out[x]={X,make_uchar3(b/k,g/k,red/k)};
}
inline FusionRounds boundedCandidates(Partners* partners,int n,Buffer<unsigned>& cur,Buffer<unsigned>& other,
        unsigned* votes,Buffer<unsigned>& count,uchar* ok,Vertex* sparse){
    count.fill();
    potential<<<(n+255)/256,256>>>(partners,n,votes,{cur.get(),count.get()});
    unsigned active=count.scalar(),first=active;
    int rounds=0;
    while(active){
        ++rounds;
        count.fill();
        claimPending<<<(active+255)/256,256>>>(partners,cur.get(),active,votes);
        decidePending<<<(active+255)/256,256>>>(partners,cur.get(),active,votes,{other.get(),count.get()},ok);
        auto left=count.scalar();
        if(left>=active)throw std::runtime_error("Bounds made no progress");
        std::swap(other,cur);
        active=left;
    }
    paintPending<<<(n+255)/256,256>>>(partners,n,votes,ok,sparse);
    return {first,rounds};
}
}
