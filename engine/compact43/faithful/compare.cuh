// Replay tests only. Restore every input which a competing update mutates
// before timing that update. Copy and comparison kernels are outside events.
#pragma once
namespace idpe::differential {
template<class T> void copyDevice(T* dest,const T* src,size_t n){
    CUDA(cudaMemcpy(dest,src,n*sizeof(T),cudaMemcpyDeviceToDevice));
}
struct Saved {
    int n;
    Buffer<float4> plane;
    Buffer<float> cost;
    Buffer<unsigned> views;
    Buffer<curandState> rng;
    Buffer<uchar> weight;
    Saved(int pixels,bool initial):n(pixels),plane(n),cost(n),views(n),
        rng(initial?n:0),weight(initial?0:size_t(n)*MAX_IMAGES){}
    void capture(const DataPassHelper& h) {
        copyDevice(plane.get(),h.plane_hypotheses_cuda,n);
        copyDevice(cost.get(),h.costs_cuda,n);
        copyDevice(views.get(),h.selected_views_cuda,n);
        if(rng.size())copyDevice(rng.get(),h.rand_states_cuda,n);
        if(weight.size())copyDevice(weight.get(),h.view_weight_cuda,weight.size());
    }
    void restore(const DataPassHelper& h)const {
        copyDevice(h.plane_hypotheses_cuda,plane.get(),n);
        copyDevice(h.costs_cuda,cost.get(),n);
        copyDevice(h.selected_views_cuda,views.get(),n);
        copyDevice(h.rand_states_cuda,rng.get(),n);
    }
};
__device__ __forceinline__ void accumulate(unsigned* tally,bool flag){
    unsigned active=__activemask(),bits=__ballot_sync(active,flag);
    if(bits && threadIdx.x%32==__ffs(bits)-1)atomicAdd(tally,__popc(bits));
}
__global__ void differences(const DataPassHelper* h,const float4* gold,const float* costs,
                           const unsigned* views,const uchar* weights,unsigned* counts,bool weak) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    int w=h->width;
    if(i>=w*h->height || (h->weak_info_cuda[i]==WEAK)!=weak)return;
    float4 a=h->plane_hypotheses_cuda[i],b=gold[i];
    bool changed=a.x!=b.x||a.y!=b.y||a.z!=b.z||a.w!=b.w;
    int2 p=make_int2(i%w,i/w);
    float x=ComputeDepthfromPlaneHypothesis(h->cameras_cuda[0],a,p);
    float y=ComputeDepthfromPlaneHypothesis(h->cameras_cuda[0],b,p);
    float cost=h->costs_cuda[i];
    bool wt=false;int mass=0;
    for(int k=0;k<h->params->num_images-1;k++)wt|=weights[i*MAX_IMAGES+k]!=h->view_weight_cuda[i*MAX_IMAGES+k];
    for(int k=0;k<h->params->num_images-1;k++)mass+=h->view_weight_cuda[i*MAX_IMAGES+k];
    accumulate(counts+8,mass==0);
    accumulate(counts+9,mass!=0 && !isfinite(cost));
    accumulate(counts+10,mass!=0 && mass!=15);
    accumulate(counts+11,changed && !wt);
    accumulate(counts+12,changed && wt);
    accumulate(counts+13,!isfinite(x));
    accumulate(counts,true);
    accumulate(counts+1,changed);
    accumulate(counts+2,!(fabsf(x-y)<=.0001f*fabsf(y)));
    accumulate(counts+3,!(fabsf(x-y)<=.01f*fabsf(y)));
    accumulate(counts+4,h->selected_views_cuda[i]!=views[i]);
    accumulate(counts+5,wt);
    accumulate(counts+6,!((isnan(cost)&&isnan(costs[i])) || fabsf(cost-costs[i])<=.001f));
    accumulate(counts+7,isnan(cost));
}
__global__ void scalarSnapshot(int iter,int parity,DataPassHelper* h){
    int x=blockIdx.x*blockDim.x+threadIdx.x;
    int y=2*(blockIdx.y*blockDim.y+threadIdx.y)+((x&1)^parity);
    if(x>=h->width || y>=h->height || h->weak_info_cuda[x+y*h->width]==WEAK)return;
    CheckerboardPropagationStrong<true>(make_int2(x,y),iter,h);
}
enum class Way { Team, Scalar, Staged, Matrix, Rows, Prune, Twin, Expanded, Bucket, Packed, PackedFull, Fold, Columns };
template<bool Weak>
inline void compete(const DataPassHelper& d,Buffer<DataPassHelper>& holder,int views,int iter,int reps) {
    int w=d.width,h=d.height,n=w*h;
    dim3 hb(32,16),hg((w+31)/32,(h+31)/32);
    auto info=holder.get();
    Saved before(n,true),ref(n,false);
    before.capture(d);
    Buffer<unsigned> counters(14);
    cudaEvent_t t0,t1;
    CUDA(cudaEventCreate(&t0));CUDA(cudaEventCreate(&t1));
    bool first=true;
    auto trial=[&](const char* label,Way plan,bool layers){
        if(views>16 && (plan==Way::Columns || plan==Way::Fold || plan==Way::Packed || plan==Way::PackedFull || plan==Way::Prune || plan==Way::Twin || plan==Way::Rows || plan==Way::Expanded || plan==Way::Bucket))return;
        auto data=d;
        if(!layers)data.layered=0;
        holder.upload(&data);
        std::vector<float> times;
        for(int run=0;run<reps;run++){
            before.restore(d);
            CUDA(cudaEventRecord(t0));
            if constexpr(Weak) {
                if(plan==Way::Scalar) {
                    BlackPixelUpdateWeak<<<hg,hb>>>(iter,info);
                    RedPixelUpdateWeak<<<hg,hb>>>(iter,info);
                }else if(plan==Way::Prune)pruneWeak<false><<<(n+127)/128,128>>>(iter,info);
                else if(plan==Way::Twin)pruneWeak<true><<<(n+127)/128,128>>>(iter,info);
                else dispatch<true>(n,iter,0,views,info,plan==Way::Matrix,plan==Way::Rows,plan==Way::Expanded||plan==Way::Bucket,plan==Way::Bucket,plan==Way::Packed?1:plan==Way::PackedFull?2:plan==Way::Fold?3:plan==Way::Columns?4:0);
            }else{
                if(plan==Way::Scalar){
                    BlackPixelUpdateStrong<<<hg,hb>>>(iter,info);
                    RedPixelUpdateStrong<<<hg,hb>>>(iter,info);
                }else if(plan==Way::Staged){
                    for(int k=0;k<2;k++){
                        scalarSnapshot<<<hg,hb>>>(iter,k,info);
                        int half=w*((h+1)/2);
                        commitParity<<<(half+255)/256,256>>>(k,info);
                    }
                }else for(int k=0;k<2;k++) dispatch<false>(w*((h+1)/2),iter,k,views,info,plan==Way::Matrix,plan==Way::Rows,plan==Way::Expanded||plan==Way::Bucket,plan==Way::Bucket,plan==Way::Packed?1:plan==Way::PackedFull?2:plan==Way::Fold?3:plan==Way::Columns?4:0);
            }
            CUDA(cudaEventRecord(t1));CUDA(cudaEventSynchronize(t1));
            float ms=0;CUDA(cudaEventElapsedTime(&ms,t0,t1));times.push_back(ms);
        }
        if(first){ref.capture(d);first=false;}
        counters.fill();
        differences<<<(n+255)/256,256>>>(info,ref.plane.get(),ref.cost.get(),ref.views.get(),ref.weight.get(),counters.get(),Weak);
        unsigned cnt[14];counters.read(cnt);
        std::sort(times.begin(),times.end());
        std::cout<<"compare "<<(Weak?"weak":"strong")<<" "<<label<<" med_ms="<<times[reps/2]
          <<" min_ms="<<times.front()<<" max_ms="<<times.back()<<" reps="<<reps
          <<" pixels="<<cnt[0]<<" plane="<<cnt[1]<<" z1e4="<<cnt[2]<<" z1pct="<<cnt[3]
          <<" views="<<cnt[4]<<" weights="<<cnt[5]<<" cost1e3="<<cnt[6]<<" nan_cost="<<cnt[7]
          <<" no_mass="<<cnt[8]<<" bad_cost_positive_mass="<<cnt[9]<<" incomplete="<<cnt[10]
          <<" plane_only="<<cnt[11]<<" plane_weights="<<cnt[12]<<" bad_z="<<cnt[13]<<std::endl;
    };
    // First row is the control for the rest. Strong scalar has a diagonal
    // read/write race inherited from upstream. The two-phase variant avoids it.
    if constexpr(Weak)trial("scalar",Way::Scalar,false);
    else trial("staged",Way::Staged,false);
    trial("team",Way::Team,true);
    trial("matrix",Way::Matrix,true);
    trial("packed",Way::Packed,true);
    trial("packed_full",Way::PackedFull,true);
    if constexpr(Weak){
        trial("fold",Way::Fold,true);
        trial("columns",Way::Columns,true);
    }
    trial("rows",Way::Rows,true);
    trial("expanded",Way::Expanded,true);
    trial("bucket",Way::Bucket,true);
    if constexpr(Weak) {
        trial("prune",Way::Prune,false);
        trial("twin",Way::Twin,false);
    }else trial("scalar",Way::Scalar,false);
    if(d.layered && reps>4) {
        trial("rows_single",Way::Rows,false);
        trial("matrix_single",Way::Matrix,false);
        trial("team_single",Way::Team,false);
    }
    before.restore(d);holder.upload(&d);
    CUDA(cudaEventDestroy(t0));CUDA(cudaEventDestroy(t1));
}
}
