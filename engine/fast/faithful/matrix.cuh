// Eight proposal rows by four source columns. Compared with the per-view
// kernel this improves texture locality and fills lanes on sparse weighted
// refinement. Each column has one camera and one reference point.
#pragma once
#include "pack_views.cuh"
#include "aperture.cuh"
namespace idpe {
struct MatrixLane {
    int lane,row,col;
    __device__ __forceinline__ MatrixLane():lane(threadIdx.x%32),row(lane&7),col(lane>>3){}
    __device__ __forceinline__ int index(int tile)const{return tile*4+col;}
    __device__ __forceinline__ float reduce(float sum,float value)const {
        #pragma unroll
        for(int j=0;j<4;j++)sum+=__shfl_sync(~0u,value,8*j+row);
        return sum;
    }
    __device__ __forceinline__ int reduce(int value)const {
        value+=__shfl_xor_sync(~0u,value,8);
        value+=__shfl_xor_sync(~0u,value,16);
        return value;
    }
    __device__ __forceinline__ float sum8(float value)const{
        float sum=0;
        #pragma unroll
        for(int j=0;j<8;j++)sum+=__shfl_sync(~0u,value,j,8);
        return sum;
    }
    __device__ __forceinline__ unsigned mask8(bool v)const {
        return 255u&(__ballot_sync(~0u,v)>>(8*col));
    }
};
}
#include "columns.cuh"
#include "certify.cuh"
#include "refine_bound.cuh"
#include "stripe.cuh"
#include "transpose.cuh"
namespace idpe {
template<bool Weak,int Pack,int Cameras=16>
__device__ __forceinline__ void tiledRefine(const MatrixLane& m,const Ray<32,Weak,(Pack==2),(Pack>=3),((Pack==11 || Pack==12)?Pack-10:0),(Pack==23)>& ray,int idx,
                                           unsigned mask,float fitCost,
                                           float4& a,float& cost,float& depth,curandState& rng,float* scratch,int probes) {
    auto h=ray.h;
    if constexpr(Weak) {
        auto fit=h->fit_plane_hypotheses_cuda[idx];
        if(fit.x==0 && fit.y==0 && fit.z==0)return;
        if constexpr(Pack){
            if(fitCost<cost){a=fit;depth=ComputeDepthfromPlaneHypothesis(h->cameras_cuda[0],a,ray.p);cost=fitCost;}
        }else ray.test(fit,a,depth,cost);
    }
    const auto& cam=h->cameras_cuda[0];
    const auto* par=h->params;
    auto p=ray.p;
    float zr=curand_uniform(&rng)*(par->depth_max-par->depth_min)+par->depth_min;
    float4 random=GenerateRandomNormal(cam,p,&rng,depth);
    float lo=(1.f-.02f)*depth,hi=(1.f+.02f)*depth;
    float zp=curand_uniform(&rng)*(hi-lo)+lo;
    float4 tilted=GeneratePerturbedNormal(cam,p,a,&rng,.02f*M_PI);
    int k=Pack?m.lane%5:m.row;
    float4 q=(k==1 || k==2)?random:k==3?tilted:a;
    float z=k==0||k==2?zr:k==4?zp:depth;
    q.w=GetDistance2Origin(cam,p,z,q);
    float actual=ComputeDepthfromPlaneHypothesis(cam,q,p);
    bool valid=k<5 && actual>=par->depth_min && actual<=par->depth_max;
    float result=0;
    if constexpr(Pack==10)result=boundedTrials(m,ray,mask,q,valid,cost,probes,scratch);
    else {
    int active=__popc(mask);
    #pragma unroll 1
    for(int t=0;t<(Pack?active:Cameras/4);t+=(Pack?6:1)){
        int col=t+m.lane/5;
        int j=Pack?sourceAtRank<Cameras>(mask,col):m.index(t);
        float weight=ray.g.at(ray.wt,j),val=0;
        if constexpr(Pack)if(m.lane>=30 || col>=active)weight=0;
        if(weight && valid){
            val=ray.ev->score(j+1,q,h);
            if constexpr(Weak)
                if(par->geom_consistency)val+=par->geom_factor*ComputeGeomConsistencyCost(p,j+1,q,h);
        }
        if constexpr(Pack){
            #pragma unroll
            for(int j=0;j<6;j++)result+=ray.g.at(weight*val,5*j+k);
        }else result=m.reduce(result,weight*val);
    }
    result=valid?result/ray.norm:FLT_MAX;
    }
    int use=-1;
    #pragma unroll
    for(int k=0;k<5;k++){
        float value=ray.g.at(result,k);
        if(value<cost){cost=value;use=k;}
    }
    if(use>=0)a=broadcastPlane(q,use);
}
template<bool Weak,int Pack=0,int Threads=128,int Cameras=16>
__global__ void __launch_bounds__(Threads) updateMatrix(int iter,int parity,DataPassHelper* h,int prefix=0) {
    static_assert(Cameras%4==0 && Cameras<=32);
    static_assert(Cameras==16 || Pack==0 || Pack==1 || Pack==3 || Pack==4);
    constexpr int tiles=Cameras/4;
    __shared__ Evidence<Weak,(Pack==2),(Pack>=3),((Pack==11 || Pack==12)?Pack-10:0),(Pack==23)> all[Threads/32];
    __shared__ float work[Threads/32][Pack==4 || Pack==9 || Pack==10?8*Cameras:1];
    Group<32> g;
    MatrixLane m;
    int group=threadIdx.x/32;
    constexpr bool transpose=Pack==7 || Pack==8 || Pack==22 || Pack==23;
    static_assert(!transpose || (Weak && Threads==128 && Cameras==16));
    __shared__ std::conditional_t<transpose,Exchange,int> shared;
    int z=blockIdx.x*(Threads/32)+group;
    int w=h->width,hh=h->height;
    bool enabled=true;
    if constexpr(Pack==22 || Pack==23){
        int side=Pack==23?0:prefix;
        int live=aperture::population[side];
        if(blockIdx.x*(Threads/32)>=live)return;
        enabled=z<live;
        int location=aperture::offset(w*hh,side,z);
        z=enabled?reinterpret_cast<const int*>(h->weak_nearest_strong)[location]:0;
    }else if constexpr(Pack==8){
        if(blockIdx.x*(Threads/32)>=bucketPopulation)return;
        enabled=z<bucketPopulation;
        z=enabled?reinterpret_cast<const int*>(h->weak_nearest_strong)[z]:0;
    }
    int x=z%w,y=z/w;
    if constexpr(!Weak)y=2*y+((x&1)^parity);
    int idx=y*w+x;
    enabled=enabled && y<hh && ((h->weak_info_cuda[idx]==WEAK)==Weak);
#ifdef IDPE_SPARSE_UPDATE
    if(enabled && !idpe::updates::compute(idx))return;
#endif
    if constexpr(!transpose)if(!enabled)return;
    int2 p=make_int2(x,y);
    const auto& cam=h->cameras_cuda[0];
    const auto* par=h->params;
    auto& ev=all[group];
    int count=par->num_images-1;
    int pos=-1,alt=-1;
    if constexpr(!Weak)pos=par->use_edge?direction(p,idx,iter,m.lane,h):coarseDirection(p,m.lane,h);
    float exchanged[tiles];
    if constexpr(transpose){
        if(!m.lane)shared.enabled[group]=enabled;
        if(enabled)ev.prepare(g,p,idx,h);
        __syncthreads();
        shared.fill(m,group,all,h,count,exchanged);
        if(!enabled)return;
    }else ev.prepare(g,p,idx,h);
    if constexpr(Weak){
        auto q=ev.patch[m.row+1];
        if(q.x>=0)pos=q.x+q.y*w;
    }else{
        alt=g.at(pos,m.row+8);
        pos=g.at(pos,m.row);
    }
    int original=pos;
    if constexpr(Weak) if(pos>=0 && h->weak_info_cuda[pos]!=STRONG)pos=-1;
    bool compare=alt>=0 && alt!=pos;
    const float cutoff=.8*expf(iter*iter/(-90.f));
    float scores[tiles],other[tiles];
    float4 plane=pos>=0?h->plane_hypotheses_cuda[pos]:float4{};
    float4 second=compare?h->plane_hypotheses_cuda[alt]:float4{};
    int source=m.lane;
    if constexpr(Weak && Pack>=3){
        unsigned same=__match_any_sync(~0u,pos)&(255u<<(8*m.col));
        if(pos>=0)source=__ffs(same)-1;
    }
    int goodDelta=0,badDelta=0;
    float threshold=.8f*expf(iter*iter/(-90.f));
    if constexpr(transpose){
        #pragma unroll
        for(int t=0;t<tiles;t++)scores[t]=exchanged[t];
    }else if constexpr(Pack==5 || Pack==6){
        Stripes<Pack==5?2:4>(m).matrix(m,g,ev,h,pos,plane,source,count,scores);
    }else if constexpr(Pack==10){
        if(prefix<0)certifiedColumns(m,g,ev,h,p,pos,plane,source,count,work[group],scores,4);
        else{
            #pragma unroll 1
            for(int t=0;t<tiles;t++){
                int j=m.index(t);
                float a=!m.row && !j?2.f:0.f;
                if(j<count && pos>=0 && m.lane==source)a=ev.score(j+1,plane,h);
                scores[t]=g.at(a,source);
            }
        }
    }else if constexpr(Pack==9){
        certifiedColumns(m,g,ev,h,p,pos,plane,source,count,work[group],scores,prefix);
    }else if constexpr(Pack==4){
        projectionColumns<Cameras>(m,g,ev,h,p,pos,plane,source,count,work[group],scores);
    }else {
    #pragma unroll 1
    for(int t=0;t<tiles;t++) {
        int j=m.index(t);
        bool active=j<count;
        float a=(m.row==0 && j==0)?2.f:0.f;
        if(active && pos>=0 && m.lane==source)a=ev.score(j+1,plane,h);
        if constexpr(Weak && (Pack==3 || Pack>=11))a=g.at(a,source);
        scores[t]=a;
        if constexpr(!Weak) {
            float b=0;
            if(compare && active) {
                b=ev.score(j+1,second,h);
                goodDelta+=int(b<threshold)-int(a<threshold);
                badDelta+=int(b>1.2f)-int(a>1.2f);
            }
            other[t]=b;
        }
    }
    }
    if constexpr(!Weak){
        int good=m.reduce(goodDelta),bad=m.reduce(badDelta);
        if(compare && (pos<0 || good>0 || (!good && bad<0))){
            pos=alt;
            #pragma unroll
            for(int k=0;k<tiles;k++)scores[k]=other[k];
        }
    }
    auto flags=m.mask8(pos>=0);
    float prior=0;
    if constexpr(Weak){
        #pragma unroll
        for(int k=0;k<8;k++){
            int j=g.at(original,k);
            if(j>=0)prior+=isSet(h->selected_views_cuda[j],m.lane)?.9f:.1f;
        }
    }else{
        int neighbors[]={idx-w,idx+w,idx-1,idx+1};
        #pragma unroll
        for(int k=0;k<4;k++){
            int j=neighbors[k];
            if((flags&(1u<<(2*k))) && unsigned(j)<unsigned(w*hh))
                prior+=isSet(h->selected_views_cuda[j],m.lane)?.9f:.1f;
        }
    }
    float prob=0;
    #pragma unroll
    for(int t=0;t<tiles;t++) {
        float a=scores[t];
        int good=__popc(m.mask8(a<cutoff)),bad=__popc(m.mask8(a>1.2f));
        float sum=m.sum8(a<cutoff?expf(a*a/(-.18f)):0.f);
        float q=bad>=3?0.f:good>2?sum/good:expf(cutoff*cutoff/(-.32f));
        q=g.at(q,8*(m.lane%4));
        if(m.lane/4==t && m.lane<count)prob=q*prior;
    }
    float norm=0;
    #pragma unroll
    for(int j=0;j<Cameras;j++)norm+=g.at(prob,j);
    float cdf=0;
    prob*=1.f/norm;
    #pragma unroll
    for(int j=0;j<Cameras;j++){
        float q=g.at(prob,j);
        if(m.lane>=j)cdf+=q;
    }
    float prev=g.at(cdf,max(0,m.lane-1));
    auto rng=h->rand_states_cuda[idx];
    float weight=0;
    #pragma unroll
    for(int t=0;t<15;t++){
        float q=curand_uniform(&rng)-FLT_EPSILON;
        weight+=m.lane<count && q<cdf && (!m.lane || q>=prev);
    }
    if(m.lane<count)h->view_weight_cuda[idx*MAX_IMAGES+m.lane]=uchar(weight);
    unsigned mask=g.vote(weight>0);
    Ray<32,Weak,(Pack==2),(Pack>=3),((Pack==11 || Pack==12)?Pack-10:0),(Pack==23)> ray{g,&ev,h,p,m.lane+1,weight,float(__reduce_add_sync(~0u,int(weight)))};
    float weighted=0;
    #pragma unroll
    for(int t=0;t<tiles;t++){
        int j=m.index(t);
        float wt=g.at(weight,j),a=scores[t];
        if constexpr(Weak){
            if(wt>0 && par->geom_consistency)
                a+=par->geom_factor*(pos>=0?ComputeGeomConsistencyCost(p,j+1,plane,h):3.f);
        }
        weighted=m.reduce(weighted,wt>0?wt*a:0.f);
    }
    float low=FLT_MAX;
    weighted/=ray.norm;
    int winner=-1;
    #pragma unroll
    for(int k=0;k<8;k++){
        float t=g.at(weighted,k);
        int j=g.at(pos,k);
        if(t<=low){winner=j;low=t;}
    }
    float4 before=h->plane_hypotheses_cuda[idx],a=before;
    float cost,fitCost=FLT_MAX;
    if constexpr(Pack && Weak){
        auto z=fitAndCurrent<Cameras>(ev,h,p,idx,a,weight,ray.norm,mask);
        cost=z.x;fitCost=z.y;
    }else cost=ray.total(a);
    float initial=cost;
    float depth=ComputeDepthfromPlaneHypothesis(cam,a,p);
    unsigned nextViews=h->selected_views_cuda[idx];
    if(winner>=0 && low<cost){
        float4 q=h->plane_hypotheses_cuda[winner];
        float z=ComputeDepthfromPlaneHypothesis(cam,q,p);
        if(z>=par->depth_min && z<=par->depth_max){
            a=q;depth=z;cost=low;nextViews=mask;
        }
    }
    tiledRefine<Weak,Pack,Cameras>(m,ray,idx,mask,fitCost,a,cost,depth,rng,work[group],abs(prefix));
    if(par->state==REFINE_INIT && !(cost<initial-.1)){a=before;cost=initial;}
    if constexpr(Weak){
        float val=weight?strongCost(p,m.lane+1,a,h):0;
        cost=g.sum(weight*val)/ray.norm;
    }
    if(!m.lane){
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
template<bool Weak>
inline void dispatch(int n,int iter,int parity,int views,DataPassHelper* h,bool matrix,bool rows,bool expanded=false,bool buckets=false,int pack=0){
    if(pack==22 || pack==23){
        if constexpr(Weak){
            if(views<=16){
                aperture::partition(n,h);
                auto blocks=(n+3)/4;
                if(pack==23)updateMatrix<true,23><<<blocks,128>>>(iter,parity,h);
                else updateMatrix<true,22><<<blocks,128>>>(iter,parity,h,0);
                updateMatrix<true,22><<<blocks,128>>>(iter,parity,h,1);
                return;
            }
        }
        pack=21;
    }
    if(pack>=19){
        if(views>16){
            auto blocks=(n+3)/4;
            if constexpr(Weak){
                if(pack==19)updateMatrix<true,3,128,32><<<blocks,128>>>(iter,parity,h);
                else if(pack==21 && views<=20)updateMatrix<true,4,128,20><<<blocks,128>>>(iter,parity,h);
                else updateMatrix<true,4,128,32><<<blocks,128>>>(iter,parity,h);
            }else{
                if(pack==21 && views<=20)updateMatrix<false,1,128,20><<<blocks,128>>>(iter,parity,h);
                else updateMatrix<false,1,128,32><<<blocks,128>>>(iter,parity,h);
                commitParity<<<(n+255)/256,256>>>(parity,h);
            }
            return;
        }
        pack=pack==19?3:4;
    }
    if(pack && views<=16){
        if(pack==18 && Weak)updateMatrix<true,12><<<(n+3)/4,128>>>(iter,parity,h);
        else if(pack==17 && Weak)updateMatrix<true,11><<<(n+3)/4,128>>>(iter,parity,h);
        else if(pack>=13 && Weak){
            updateMatrix<true,10><<<(n+3)/4,128>>>(iter,parity,h,pack==16?-2:2*(pack-13));
        }else if(pack>=9 && Weak){
            updateMatrix<true,9><<<(n+3)/4,128>>>(iter,parity,h,pack==9?0:pack-7);
        }else if(pack==8 && Weak){
            groupRays<true>(n,0,h);
            updateMatrix<true,8><<<(n+3)/4,128>>>(iter,parity,h);
        }else if(pack==7 && Weak)updateMatrix<true,7><<<(n+3)/4,128>>>(iter,parity,h);
        else if(pack==6 && Weak)updateMatrix<true,6><<<(n+3)/4,128>>>(iter,parity,h);
        else if(pack==5 && Weak)updateMatrix<true,5><<<(n+3)/4,128>>>(iter,parity,h);
        else if(pack==4 && Weak)updateMatrix<true,4><<<(n+3)/4,128>>>(iter,parity,h);
        else if(pack==3 && Weak)updateMatrix<true,3><<<(n+3)/4,128>>>(iter,parity,h);
        else if(pack==1 || pack>=3)updateMatrix<Weak,1><<<(n+3)/4,128>>>(iter,parity,h);
        else updateMatrix<Weak,2><<<(n+3)/4,128>>>(iter,parity,h);
        if constexpr(!Weak)commitParity<<<(n+255)/256,256>>>(parity,h);
        return;
    }
    if(expanded && views<=16)return launchRows<Weak,true>(n,iter,parity,h,buckets);
    if(rows && views<=16)return launchRows<Weak>(n,iter,parity,h);
    if(!matrix && !pack)return launchTeam<Weak>(n,iter,parity,views,h);
    // A full warp can represent up to 31 source probabilities in order.
    // Original unpacked control for more than 16 positive sources.
    if(views>16)updateMatrix<Weak,0,128,32><<<(n+3)/4,128>>>(iter,parity,h);
    else updateMatrix<Weak><<<(n+3)/4,128>>>(iter,parity,h);
    if constexpr(!Weak)commitParity<<<(n+255)/256,256>>>(parity,h);
}
}
