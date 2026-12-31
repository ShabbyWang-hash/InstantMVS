// One weak ray per thread. A camera with three bad proposal costs has zero
// sampling mass for every possible suffix. A refinement with a losing partial
// sum cannot recover, because every remaining term is nonnegative.
#pragma once
namespace idpe {
struct WeakRay {
    int2 p;
    DataPassHelper* h;
    unsigned selected;
    float norm;
    const uchar* weights;
    __device__ __forceinline__ float geom(int j,float4 a) const {
        return h->params->geom_consistency?h->params->geom_factor*ComputeGeomConsistencyCost(p,j+1,a,h):0.f;
    }
    __device__ __forceinline__ float score(float4 a,float best) const {
        float sum=0;
        #pragma unroll 1
        for(unsigned bits=selected;bits;bits&=bits-1) {
            int j=__ffs(bits)-1;
            float penalty=geom(j,a);
            float weight=weights[j];
            if((sum+weight*penalty)/norm>=best) return best;
            float cost=weakCost(p,j+1,a,h);
            sum+=weight*(cost+penalty);
            if(sum/norm>=best)return best;
        }
        return sum/norm;
    }
    __device__ __forceinline__ void improve(float4 trial,float4& a,float& depth,float& cost)const {
        float z=ComputeDepthfromPlaneHypothesis(h->cameras_cuda[0],trial,p);
        if(!(z>=h->params->depth_min && z<=h->params->depth_max)) return;
        float value=score(trial,cost);
        if(value<cost){a=trial;depth=z;cost=value;}
    }
    __device__ __forceinline__ void refine(int idx,float4& a,float& depth,float& cost,curandState& rng)const{
        const auto& c=h->cameras_cuda[0];
        const auto* param=h->params;
        float4 fit=h->fit_plane_hypotheses_cuda[idx];
        if(fit.x==0 && fit.y==0 && fit.z==0)return;
        improve(fit,a,depth,cost);
        const float4 before=a;
        float d=depth;
        float zr=curand_uniform(&rng)*(param->depth_max-param->depth_min)+param->depth_min;
        float4 random=GenerateRandomNormal(c,p,&rng,d);
        float lo=(1.f-.02f)*d,hi=(1.f+.02f)*d;
        float zp=curand_uniform(&rng)*(hi-lo)+lo;
        float4 tilted=GeneratePerturbedNormal(c,p,before,&rng,.02f*M_PI);
        #pragma unroll 1
        for(int k=0;k<5;k++) {
            float4 q=(k==1||k==2)?random:(k==3?tilted:before);
            float z=(k==0||k==2)?zr:(k==4?zp:d);
            q.w=GetDistance2Origin(c,p,z,q);
            improve(q,a,depth,cost);
        }
    }
};
template<bool Twin=false,int MaxViews=16>
__global__ void __launch_bounds__(128) pruneWeak(int iter,DataPassHelper* h) {
    int idx=blockIdx.x*blockDim.x+threadIdx.x;
    int w=h->width;
    if(idx>=w*h->height || h->weak_info_cuda[idx]!=WEAK)return;
    int2 p=make_int2(idx%w,idx/w);
    const auto& cam=h->cameras_cuda[0];
    auto param=h->params;
    int n=param->num_images-1;
    int q[8],same[8];
    unsigned views[8];
    float scores[MaxViews][8],pdf[MaxViews];
    const auto anchors=h->neighbours_cuda+idx*NEIGHBOUR_NUM+1;
    #pragma unroll
    for(int k=0;k<8;k++){
        auto xy=anchors[k];
        int j=xy.x>=0?xy.y*w+xy.x:-1;
        views[k]=j>=0?h->selected_views_cuda[j]:0;
        q[k]=j>=0 && h->weak_info_cuda[j]==STRONG?j:-1;
        same[k]=k;
        #pragma unroll
        for(int t=0;t<k;t++)if(q[k]==q[t])same[k]=t;
    }
    float cutoff=.8*expf(iter*iter/(-90.f));
    float mass=0;
    #pragma unroll 1
    for(int j=0;j<n;j++){
        int good=0,bad=0;
        float sum=0,prior=0;
        if constexpr(Twin){
            #pragma unroll 1
            for(int k=0;k<8;k+=2){
                float2 pair=twoCosts(p,j+1,q[k],q[k+1],h);
                #pragma unroll
                for(int u=0;u<2;u++){
                    int key=k+u;
                    float value=q[key]>=0?(u?pair.y:pair.x):(key==0 && !j?2.f:0.f);
                    scores[j][key]=value;
                    if(value>1.2f)bad++;
                    if(value<cutoff){sum+=expf(value*value/(-.18f));good++;}
                    if(anchors[key].x>=0)prior+=isSet(views[key],j)?.9f:.1f;
                }
                if(j && bad>=3)break;
            }
        }else{
        #pragma unroll 1
        for(int k=0;k<8;k++){
            int i=q[k];
            float value=(k==0 && j==0)?2.f:0.f;
            if(i>=0){
                value=same[k]<k?scores[j][same[k]]:weakCost(p,j+1,h->plane_hypotheses_cuda[i],h);
            }
            scores[j][k]=value;
            if(value>1.2f)bad++;
            // Subtracting FLT_EPSILON from the draw permits a negative
            // sample. The first column can therefore win at zero mass.
            if(j && bad>=3)break;
            if(value<cutoff){sum+=expf(value*value/(-.18f));good++;}
            if(anchors[k].x>=0)prior+=isSet(views[k],j)?.9f:.1f;
        }
        }
        float v=bad>=3?0.f:prior*(good>2?sum/good:expf(cutoff*cutoff/(-.32f)));
        pdf[j]=v;mass+=v;
    }
    auto rng=h->rand_states_cuda[idx];
    float inv=1.f/mass,cdf=0;
    #pragma unroll 1
    for(int j=0;j<n;j++) {cdf+=pdf[j]*inv;pdf[j]=cdf;}
    uchar weight[MaxViews]={};
    #pragma unroll 1
    for(int k=0;k<15;k++) {
        float draw=curand_uniform(&rng)-FLT_EPSILON;
        for(int j=0;j<n;j++) if(pdf[j]>draw){weight[j]++;break;}
    }
    unsigned mask=0;
    float norm=0;
    for(int j=0;j<n;j++) {
        h->view_weight_cuda[idx*MAX_IMAGES+j]=weight[j];
        if(weight[j]){mask|=1u<<j;norm+=weight[j];}
    }
    WeakRay ray{p,h,mask,norm,weight};
    float low=FLT_MAX;
    int best=-1;
    #pragma unroll 1
    for(int k=0;k<8;k++){
        float s=0;
        int i=q[k];
        for(unsigned bits=mask;bits;bits&=bits-1){
            int j=__ffs(bits)-1;
            float v=scores[j][k];
            if(param->geom_consistency)
                v+=i>=0?ray.geom(j,h->plane_hypotheses_cuda[i]):3.f*param->geom_factor;
            s+=weight[j]*v;
        }
        s/=norm;
        if(s<=low){low=s;best=i;}
    }
    float4 before=h->plane_hypotheses_cuda[idx],a=before;
    float cost=ray.score(a,FLT_MAX),initial=cost;
    float depth=ComputeDepthfromPlaneHypothesis(cam,a,p);
    if(best>=0 && low<cost){
        auto trial=h->plane_hypotheses_cuda[best];
        float z=ComputeDepthfromPlaneHypothesis(cam,trial,p);
        if(z>=param->depth_min && z<=param->depth_max){
            a=trial;depth=z;cost=low;h->selected_views_cuda[idx]=mask;
        }
    }
    ray.refine(idx,a,depth,cost,rng);
    if(param->state==REFINE_INIT && !(cost<initial-.1))a=before;
    float final=0;
    for(unsigned bits=mask;bits;bits&=bits-1){
        int j=__ffs(bits)-1;
        final+=weight[j]*strongCost(p,j+1,a,h);
    }
    h->rand_states_cuda[idx]=rng;
    h->plane_hypotheses_cuda[idx]=a;
    h->costs_cuda[idx]=final/norm;
}
}
