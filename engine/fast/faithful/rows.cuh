// One eight-lane row per ray. All active lanes in a warp evaluate the same
// camera in the expensive propagation loop. Keep the matrix in shared memory.
#pragma once
namespace idpe {
struct EightRows {
    float values[16][8];
    __device__ __forceinline__ float& at(int k,int j){return values[j][k^(j&7)];}
    __device__ __forceinline__ float probability(int col,int count,float cut,float prior) {
        if(col>=count)return 0;
        int good=0,bad=0;
        float sum=0;
        #pragma unroll
        for(int k=0;k<8;k++) {
            float val=at(k,col);
            if(val<cut){sum+=expf(val*val/(-.18f));good++;}
            if(val>1.2f)bad++;
        }
        return bad>=3?0.f:(good>2?sum/good:expf(cut*cut/(-.32f)))*prior;
    }
};
template<bool Weak,bool Expanded>
struct RowMemory {
    Evidence<Weak,Expanded> ev;
    EightRows primary;
    float second[Weak?1:16][8];
};
template<bool Weak,bool Expanded>
struct RowRay {
    Group<8> g;
    DataPassHelper* h;
    Evidence<Weak,Expanded>* ev;
    int2 p;
    float wt0,wt1,norm;
    unsigned chosen;
    __device__ __forceinline__ float addGeom(float v,int j,float4 a) const {
        if constexpr(Weak) if(h->params->geom_consistency)
            v+=h->params->geom_factor*ComputeGeomConsistencyCost(p,j,a,h);
        return v;
    }
    __device__ __forceinline__ float weight(int j) const {
        return g.at(j<8?wt0:wt1,j&7);
    }
    template<bool Rescore=false>
    __device__ __forceinline__ float total(float4 a)const {
        float cost=0;
        #pragma unroll 1
        for(int i=0;i<(chosen>255?2:1);i++) {
            float wt=i?wt1:wt0;
            int j=8*i+g.lane+1;
            float val=0;
            if(wt) {
                if constexpr(Rescore)val=strongCost(p,j,a,h);
                else val=addGeom(ev->score(j,a,h),j,a);
            }
            #pragma unroll
            for(int k=0;k<8;k++)cost+=g.at(wt*val,k);
        }
        return cost/norm;
    }
    __device__ __forceinline__ void refine(int idx,float4& a,float& depth,float& cost,curandState& rng) const {
        const auto& c=h->cameras_cuda[0];
        const auto* par=h->params;
        if constexpr(Weak) {
            auto fit=h->fit_plane_hypotheses_cuda[idx];
            if(fit.x==0 && fit.y==0 && fit.z==0)return;
            float z=ComputeDepthfromPlaneHypothesis(c,fit,p);
            if(z>=par->depth_min && z<=par->depth_max) {
                float value=total(fit);
                if(value<cost) {a=fit;depth=z;cost=value;}
            }
        }
        float zr=curand_uniform(&rng)*(par->depth_max-par->depth_min)+par->depth_min;
        float4 random=GenerateRandomNormal(c,p,&rng,depth);
        float lo=(1.f-.02f)*depth,hi=(1.f+.02f)*depth;
        float zp=curand_uniform(&rng)*(hi-lo)+lo;
        float4 tilted=GeneratePerturbedNormal(c,p,a,&rng,.02f*M_PI);
        int k=g.lane;
        float4 q=(k==1 || k==2)?random:k==3?tilted:a;
        float z=k==0||k==2?zr:k==4?zp:depth;
        q.w=GetDistance2Origin(c,p,z,q);
        float actual=ComputeDepthfromPlaneHypothesis(c,q,p);
        bool valid=k<5 && actual>=par->depth_min && actual<=par->depth_max;
        float result=0;
        for(unsigned bits=chosen;bits;bits&=bits-1){
            int j=__ffs(bits);
            float wt=weight(j-1);
            if(valid)result+=wt*addGeom(ev->score(j,q,h),j,q);
        }
        result=valid?result/norm:FLT_MAX;
        int use=-1;
        #pragma unroll
        for(int k=0;k<5;k++){
            float val=g.at(result,k);
            if(val<cost){cost=val;use=k;}
        }
        if(use>=0)a=make_float4(g.at(q.x,use),g.at(q.y,use),g.at(q.z,use),g.at(q.w,use));
    }
};
template<bool Weak,bool Expanded=false,int Threads=128>
__global__ void __launch_bounds__(Threads) rowUpdate(int iter,int parity,DataPassHelper* h,bool compact=false){
    __shared__ RowMemory<Weak,Expanded> all[Threads/8];
    Group<8> g;
    const int group=threadIdx.x/8,lane=g.lane;
    int z=blockIdx.x*(Threads/8)+group;
    int w=h->width,hh=h->height;
    int idx;
    if(compact){
        if(z>=bucketPopulation)return;
        idx=reinterpret_cast<const int*>(h->weak_nearest_strong)[z];
    }else{
        idx=position<Weak>(z,w,parity);
        if(idx>=w*hh || (h->weak_info_cuda[idx]==WEAK)!=Weak)return;
    }
    int x=idx%w,y=idx/w;
    int2 p=make_int2(x,y);
    auto& mem=all[group];
    auto& ev=mem.ev;
    const auto* par=h->params;
    const auto& cam=h->cameras_cuda[0];
    int views=par->num_images-1;
    int pos=-1,alt=-1;
    if constexpr(!Weak){
        if(par->use_edge){
            pos=direction(p,idx,iter,lane,h);
            alt=direction(p,idx,iter,lane+8,h);
            if(alt==pos)alt=-1;
        } else pos=coarseDirection(p,lane,h);
    }
    ev.prepare(g,p,idx,h);
    int anchor=-1;
    if constexpr(Weak){
        auto q=ev.patch[lane+1];
        if(q.x>=0){
            anchor=q.x+q.y*w;
            if(h->weak_info_cuda[anchor]==STRONG)pos=anchor;
        }
    }
    float4 plane=pos>=0?h->plane_hypotheses_cuda[pos]:float4{};
    float4 other=alt>=0?h->plane_hypotheses_cuda[alt]:float4{};
    int good=0,bad=0;
    float cut=.8f*expf(iter*iter/(-90.f));
    unsigned equal=__match_any_sync(g.mask,pos);
    int first=__ffs(equal)-1-g.first;
    #pragma unroll 1
    for(int j=0;j<views;j++){
        float cost=0;
        if(pos>=0 && lane==first)cost=ev.score(j+1,plane,h);
        cost=g.at(cost,first);
        if(pos<0 && lane==0 && j==0)cost=2.f;
        mem.primary.at(lane,j)=cost;
        if constexpr(!Weak) if(alt>=0){
            float altCost=ev.score(j+1,other,h);
            mem.second[j][lane]=altCost;
            good+=int(altCost<cut)-int(cost<cut);
            bad+=int(altCost>1.2f)-int(cost>1.2f);
        }
    }
    if constexpr(!Weak)if(alt>=0 && (pos<0 || good>0 || (good==0 && bad<0))){
        pos=alt;
        for(int j=0;j<views;j++)mem.primary.at(lane,j)=mem.second[j][lane];
    }
    __syncwarp(g.mask);
    unsigned flags=g.vote(pos>=0);
    float prior0=0,prior1=0;
    if constexpr(Weak){
        #pragma unroll
        for(int k=0;k<8;k++) {
            int j=g.at(anchor,k);
            if(j>=0){
                unsigned v=h->selected_views_cuda[j];
                prior0+=isSet(v,lane)?.9f:.1f;
                prior1+=isSet(v,lane+8)?.9f:.1f;
            }
        }
    }else{
        int neighbors[]={idx-w,idx+w,idx-1,idx+1};
        #pragma unroll
        for(int k=0;k<4;k++){
            int j=neighbors[k];
            if((flags&(1u<<(2*k))) && unsigned(j)<unsigned(w*hh)){
                unsigned v=h->selected_views_cuda[j];
                prior0+=isSet(v,lane)?.9f:.1f;
                prior1+=isSet(v,lane+8)?.9f:.1f;
            }
        }
    }
    float cutoff=.8*expf(iter*iter/(-90.f));
    float prob0=mem.primary.probability(lane,views,cutoff,prior0);
    float prob1=mem.primary.probability(lane+8,views,cutoff,prior1);
    float total=g.sum(prob0);
    #pragma unroll
    for(int k=0;k<8;k++)total+=g.at(prob1,k);
    float scale=1.f/total,low=0,high=0;
    #pragma unroll
    for(int k=0;k<8;k++){
        float v=g.at(prob0*scale,k);
        if(k<=lane)low+=v;
        high+=v;
    }
    float middle=high;
    #pragma unroll
    for(int k=0;k<8;k++){
        float v=g.at(prob1*scale,k);
        if(k<=lane)high+=v;
    }
    float before0=g.at(low,max(0,lane-1)),before1=g.at(high,max(0,lane-1));
    if(!lane)before1=middle;
    auto rng=h->rand_states_cuda[idx];
    float w0=0,w1=0;
    #pragma unroll
    for(int t=0;t<15;t++){
        float draw=curand_uniform(&rng)-FLT_EPSILON;
        w0+=(lane<views && draw<low && (!lane || draw>=before0));
        w1+=(lane+8<views && draw<high && draw>=before1);
    }
    if(lane<views)h->view_weight_cuda[idx*MAX_IMAGES+lane]=uchar(w0);
    if(lane+8<views)h->view_weight_cuda[idx*MAX_IMAGES+lane+8]=uchar(w1);
    unsigned mask=g.vote(w0>0)|(g.vote(w1>0)<<8);
    float norm=g.sum(w0+w1);
    RowRay<Weak,Expanded> ray{g,h,&ev,p,w0,w1,norm,mask};
    float weighted=0;
    for(unsigned bits=mask;bits;bits&=bits-1){
        int j=__ffs(bits)-1;
        float val=mem.primary.at(lane,j);
        if constexpr(Weak){
            if(par->geom_consistency)
                val+=par->geom_factor*(pos>=0?ComputeGeomConsistencyCost(p,j+1,plane,h):3.f);
        }
        weighted+=ray.weight(j)*val;
    }
    weighted/=norm;
    float minimum=FLT_MAX;
    int winner=-1;
    #pragma unroll
    for(int k=0;k<8;k++){
        float t=g.at(weighted,k);
        int j=g.at(pos,k);
        if(t<=minimum){minimum=t;winner=j;}
    }
    float4 before=h->plane_hypotheses_cuda[idx],a=before;
    float cost=ray.total(a),initial=cost;
    float depth=ComputeDepthfromPlaneHypothesis(cam,a,p);
    unsigned nextViews=h->selected_views_cuda[idx];
    if(winner>=0 && minimum<cost){
        float4 q=h->plane_hypotheses_cuda[winner];
        float z=ComputeDepthfromPlaneHypothesis(cam,q,p);
        if(z>=par->depth_min && z<=par->depth_max){
            a=q;depth=z;cost=minimum;nextViews=mask;
        }
    }
    ray.refine(idx,a,depth,cost,rng);
    if(par->state==REFINE_INIT && !(cost<initial-.1)){a=before;cost=initial;}
    if constexpr(Weak)cost=ray.template total<true>(a);
    if(!lane){
        h->rand_states_cuda[idx]=rng;
        if constexpr(Weak){
            h->plane_hypotheses_cuda[idx]=a;
            h->costs_cuda[idx]=cost;
            h->selected_views_cuda[idx]=nextViews;
        }else{
            h->fit_plane_hypotheses_cuda[idx]=a;
            h->next_costs[idx]=cost;
            h->next_views[idx]=nextViews;
        }
    }
}
template<bool Weak,bool Expanded=false>
inline void launchRows(int n,int iter,int parity,DataPassHelper* h,bool compact=false) {
    if(compact)groupRays<Weak>(n,parity,h);
    rowUpdate<Weak,Expanded><<<(n+15)/16,128>>>(iter,parity,h,compact);
    if constexpr(!Weak)commitParity<<<(n+255)/256,256>>>(parity,h);
}
}
