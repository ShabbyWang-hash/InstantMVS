#include "byte.cuh"
// Evaluate the plane-by-camera matrix with a group of lanes per reference ray.
// One group owns the entire decision. All members follow the same random walk.
// All nine reference supports of a weak pixel are prepared once for that update.
#pragma once
namespace idpe {
template<int Width>
struct Group {
    unsigned lane,first,mask;
    static_assert(Width==8 || Width==16 || Width==32);
    __device__ __forceinline__ Group() {
        lane=threadIdx.x%Width;
        first=(threadIdx.x&31u)-lane;
        mask=(0xffffffffu>>(32-Width))<<first;
    }
    __device__ __forceinline__ unsigned vote(bool on) const {
        return (__ballot_sync(mask,on)&mask)>>first;
    }
    __device__ __forceinline__ int at(int x,int index) const {
        return __shfl_sync(mask,x,index,Width);
    }
    __device__ __forceinline__ float at(float x,int index) const {
        return __shfl_sync(mask,x,index,Width);
    }
    __device__ __forceinline__ float sum(float x) const {
        // Preserve DPE's summation order over the pair list.
        float result=0;
        #pragma unroll
        for(int j=0;j<Width;j++) result+=at(x,j);
        return result;
    }
};
struct PatchData { int x,y; float inv,mean,var; };
template<bool Weak,bool Expanded=false,bool Fold=false,int Flight=0,bool RemoteOnly=false>
struct Evidence {
    static_assert(!RemoteOnly || (Weak && Fold && Flight==0));
    static constexpr int centerCount=RemoteOnly?0:36;
    static constexpr int taps=centerCount+(Weak?72:0);
    float w[taps], wx[taps];
    PatchData patch[Weak?9:1];
    // Retain the eight-word bank offset for transposed four-ray blocks.
    float sums[RemoteOnly?1:3][RemoteOnly?10:6];
    int stride;
    // A repeated anchor has the same offsets, luma, projective domain,
    // bilaterals, source sample and view bit. Keep its multiplicity.
    // The first sum is dead after the central statistics are written.
    template<int N>
    __device__ __forceinline__ void preparePart(int k,int x,int y,int spacing,float center,int row) {
        auto ref=g_pair[0].image;
        float W=0,X=0,XX=0;
        #pragma unroll
        for(int i=0;i<(N==6?1:3);i++) {
            int dx=(N==6 ? 2*row-5:i-1)*spacing;
            float sw=0,sx=0,sxx=0;
            #pragma unroll
            for(int j=0;j<N;j++){
                int dy=(N==6?2*j-5:j-1)*spacing;
                float a=chart_sampling::luma(ref,chart_sampling::x(x,dx)+.5f,chart_sampling::y(y,dy)+.5f);
                float b=ComputeBilateralWeight(dx,dy,a,center,5.f,3.f);
                int idx=N==6 ? 6*row+j : centerCount+9*(k-1)+i*3+j;
                w[idx]=b; wx[idx]=b*a;
                sw+=b; sx+=b*a; sxx+=b*a*a;
            }
            W+=sw; X+=sx; XX+=sxx;
        }
        if constexpr(N==6) {
            sums[0][row]=W; sums[1][row]=X; sums[2][row]=XX;
        } else {
            float inv=1.f/W,mean=X*inv;
            patch[k]={x,y,inv,mean,XX*inv-mean*mean};
        }
    }
    template<int Width>
    __device__ __forceinline__ void prepare(const Group<Width>& g,int2 p,int idx,const DataPassHelper* h) {
        int lane=g.lane;
        auto ref=g_pair[0].image;
        float center=chart_sampling::luma(ref,p.x+.5f,p.y+.5f);
        int s=Weak ? h->radius_cuda[idx]/5:1;
        if constexpr(!RemoteOnly)if(lane<6) preparePart<6>(0,p.x,p.y,s,center,lane);
        if constexpr(Weak) if(Width==8 || (lane>=6 && lane<14)) {
            int k=Width==8 ? lane+1:lane-5;auto q=GetNeighbourPoint(p,k,h);
            if(q.x>=0 && q.y>=0) preparePart<3>(k,q.x,q.y,5,center,0);
            else patch[k]={-1,-1,0,0,0};
        }
        __syncwarp(g.mask);
        if(lane==0) {
            if constexpr(RemoteOnly){
                stride=0;patch[0]={p.x,p.y,0,0,0};
            }else{
                float W=0,X=0,XX=0;
                #pragma unroll
                for(int i=0;i<6;i++) {
                    W+=sums[0][i];X+=sums[1][i];XX+=sums[2][i];
                }
                float inv=1.f/W,mean=X*inv;
                stride=s;patch[0]={p.x,p.y,inv,mean,XX*inv-mean*mean};
            }
            if constexpr(Weak && Fold){
                unsigned bits=1u<<8; // one past the final remote
                #pragma unroll
                for(int k=2;k<=8;k++){
                    if(patch[k].x!=patch[k-1].x || patch[k].y!=patch[k-1].y)
                        bits|=1u<<(k-1);
                }
                sums[0][0]=__uint_as_float(bits);
            }
        }
        __syncwarp(g.mask);
    }
#ifdef IDPE_ORDER_MOMENTS
    __device__ __forceinline__ static void terms(float& a,float& b,float& c,float w,float wx,float y){
        float wy=__fmul_rn(w,y);
        a=__fmaf_rn(w,y,a);
        b=__fmaf_rn(wy,y,b);
        c=__fmaf_rn(wx,y,c);
    }
    __device__ __forceinline__ float costOf(int k,float Y,float YY,float XY)const{
        auto p=patch[k];
        float mean=__fmul_rn(Y,p.inv);
        float v=__fmaf_rn(-mean,mean,__fmul_rn(YY,p.inv));
        if(v<1.e-5f)return 2.f;
        float c=__fmaf_rn(-p.mean,mean,__fmul_rn(XY,p.inv));
        return fmaxf(0.f,fminf(2.f,__fadd_rn(1.f,-__fdividef(c,sqrtf(__fmul_rn(p.var,v))))));
    }
#endif
    template<int N>
    __device__ __forceinline__ float scorePatch(int k,int step,Projective H,cudaTextureObject_t src,int view,
                                               cudaTextureObject_t layered) const {
        int x=patch[k].x,y=patch[k].y;
        if(patch[k].var<1e-5f) return 2;
        RECORD_TAPS(!Weak?2:(N==6?3:4),N*N);
        float Y=0,YY=0,XY=0;
        #pragma unroll (Expanded||(Flight && N==3)?N:1)
        for(int i=0;i<N;i++) {
            int dx=(N==6?2*i-5:i-1)*step;
            float a=0,b=0,c=0;
            #pragma unroll
            for(int j=0;j<N;j++){
                int dy=(N==6?2*j-5:j-1)*step;
                float2 q=H.at(chart_sampling::x(x,dx),chart_sampling::y(y,dy));
                float sample=layered ? layeredLuma(layered,q.x+.5f,q.y+.5f,view)
                                     : chart_sampling::luma(src,q.x+.5f,q.y+.5f);
                int n=N==6 ? 6*i+j :centerCount+9*(k-1)+3*i+j;
                float weight=w[n];
#ifdef IDPE_ORDER_MOMENTS
                terms(a,b,c,weight,wx[n],sample);
#else
                a+=weight*sample;b+=weight*sample*sample;c+=wx[n]*sample;
#endif
            }
#ifdef IDPE_ORDER_MOMENTS
            Y=__fadd_rn(Y,a);YY=__fadd_rn(YY,b);XY=__fadd_rn(XY,c);
#else
            Y+=a;YY+=b;XY+=c;
#endif
        }
#ifdef IDPE_ORDER_MOMENTS
        return costOf(k,Y,YY,XY);
#else
        float inv=patch[k].inv,ybar=Y*inv,vy=YY*inv-ybar*ybar;
        if(vy<1e-5f) return 2.f;
        return fmaxf(0.f,fminf(2.f,1.f-(XY*inv-patch[k].mean*ybar)/sqrtf(patch[k].var*vy)));
#endif
    }
#include "prefetch.cuh"
    __device__ __forceinline__ float score(int j,float4 a,const DataPassHelper* h) const {
        const auto& src=g_pair[j];
        auto H=transform(effectivePlane(a,h->cameras_cuda[0]),src);
        int width=h->width,height=h->height;
        if(H.outside(patch[0].x,patch[0].y,width,height)) return 2.f;
        int view=h->layer_indices[j];
        float center=2.f;
        if constexpr(!RemoteOnly)if(stride)center=scorePatch<6>(0,stride,H,src.image,view,h->layered);
        if constexpr(!Weak) return center;
        else if constexpr(Flight==2){
            static_assert(Fold);
            return streamRemote(center,H,j,view,src.image,h);
        }else {
            float costs=0;
            int n=0;
            unsigned boundaries=0;
            if constexpr(Fold) boundaries=__float_as_uint(sums[0][0]);
            int next;
            #pragma unroll 1
            for(int k=1;k<=8;k=next){
                if constexpr(Fold){next=__ffs(boundaries);boundaries&=boundaries-1;}
                else next=k+1;
                const auto& pt=patch[k];
                if(pt.x<0)continue;
                float value=2.f;
                if(H.outside(pt.x,pt.y,width,height)){
                    if(!isSet(h->selected_views_cuda[pt.x+pt.y*width],j-1)) continue;
                }else value=scorePatch<3>(k,5,H,src.image,view,h->layered);
                costs+=value;n++;
                if constexpr(Fold){
                    // Preserve IEEE accumulation even for runs longer than two.
                    #pragma unroll 1
                    for(int r=k+1;r<next;r++){costs+=value;n++;}
                }
            }
            return n?.25f*center+.75f*fminf(2.f,costs/n):center;
        }
    }
};
// On the first scale the release uses four near and four far wedges.
__device__ __forceinline__ int coarseDirection(int2 p,int lane,const DataPassHelper* h) {
    if(lane>=8)return -1;
    int k=lane>>1;
    int dx=k<2?0:k==2?-1:1;
    int dy=k>=2?0:k==0?-1:1;
    int width=h->width,height=h->height;
    int chosen=-1;
    float cost=FLT_MAX;
    bool far=lane&1;
    #pragma unroll 1
    for(int t=0;t<(far?11:7);t++){
        int shift=(t+1)>>1;
        int dist=far ? 3+2*t : 1+shift;
        int side=far ? 0 : (t&1)?-shift:shift;
        int x=p.x+dist*dx+side*(dy!=0);
        int y=p.y+dist*dy+side*(dx!=0);
        if(unsigned(x)>=unsigned(width)||unsigned(y)>=unsigned(height))continue;
        int q=y*width+x;
        float a=h->costs_cuda[q];
        if(chosen<0 || a<cost){cost=a;chosen=q;}
    }
    return chosen;
}
// Original 8 adaptive and 8 short-search candidates, one per lane.
// The diagonal offsets and edge condition mirror the implementation.
__device__ __forceinline__ int direction(int2 p,int idx,int iter,int lane,const DataPassHelper* h) {
    if(lane>=16) return -1;
    int k=lane&7;
    int dx=(k<2)?0:((k&1)?1:-1);
    int dy=k<2?((k&1)?1:-1):k<4?0:((k==5 || k==6)?1:-1);
    int w=h->width,hh=h->height;
    bool edge=h->edge_cuda[idx];
    if(lane>=8 && edge) return -1;
    int count=11,gap=2;
    if(lane<8 && !edge) {
        short2 e=h->edge_neigh_cuda[idx*8+k];
        float d=sqrtf(float((e.x-p.x)*(e.x-p.x)+(e.y-p.y)*(e.y-p.y)));
        if(k>=4) d/=sqrt(2.);
        float upper=max(w,hh)/30.f;
        if(e.x<0||e.y<0||d>upper) d=k<4?upper:float(upper/sqrt(2.));
        count=min(max(11,int(d/2)),22);
        gap=max(int(d/count),2);
        if(k<4) gap&=~1;
    }
    int shift=max(1,5-2*iter);
    int x=p.x+shift*dx+(k>4 && (k&1)?dx:0);
    int y=p.y+shift*dy+(k>4 && !(k&1)?dy:0);
    int pos=-1;
    float cost=FLT_MAX;
    #pragma unroll 1
    for(int s=0;s<count;s++,x+=gap*dx,y+=gap*dy){
        if(unsigned(x)>=unsigned(w)||unsigned(y)>=unsigned(hh)) break;
        float t=h->costs_cuda[y*w+x];
        if(t<cost){ cost=t; pos=y*w+x; }
    }
    return pos;
}
template<int Width,bool Weak,bool Expanded=false,bool Fold=false,int Flight=0,bool RemoteOnly=false>
struct Ray {
    Group<Width> g;
    Evidence<Weak,Expanded,Fold,Flight,RemoteOnly>* ev;
    DataPassHelper* h;
    int2 p;
    int view;
    float wt,norm;
    __device__ __forceinline__ float withGeom(float4 a,float val) const {
        if constexpr(Weak) {
            if(h->params->geom_consistency) val+=h->params->geom_factor*ComputeGeomConsistencyCost(p,view,a,h);
        }
        return val;
    }
    __device__ __forceinline__ float total(float4 a) const {
        float val=0;
        if(wt) val=wt*withGeom(a,ev->score(view,a,h));
        return g.sum(val)/norm;
    }
    __device__ __forceinline__ void test(float4 trial,float4& chosen,float& depth,float& cost) const {
        float z=ComputeDepthfromPlaneHypothesis(h->cameras_cuda[0],trial,p);
        if(!(z>=h->params->depth_min && z<=h->params->depth_max)) return;
        float val=total(trial);
        if(val<cost) {chosen=trial; cost=val; depth=z;}
    }
    __device__ __forceinline__ void refine(int idx,float4& a,float& depth,float& cost,curandState& rng) const {
        if constexpr(Weak) {
            float4 fit=h->fit_plane_hypotheses_cuda[idx];
            if(fit.x==0 && fit.y==0 && fit.z==0) return;
            test(fit,a,depth,cost);
        }
        const Camera& camera=h->cameras_cuda[0];
        const auto* par=h->params;
        float zr=curand_uniform(&rng)*(par->depth_max-par->depth_min)+par->depth_min;
        float4 random=GenerateRandomNormal(camera,p,&rng,depth);
        float lo=(1.f-.02f)*depth,hi=(1.f+.02f)*depth;
        float zp=curand_uniform(&rng)*(hi-lo)+lo;
        float4 tilted=GeneratePerturbedNormal(camera,p,a,&rng,.02f*M_PI);
        const float4 start=a;
        float z=depth;
        #pragma unroll 1
        for(int i=0;i<5;i++){
            float4 t=(i==1 || i==2)?random:i==3?tilted:start;
            float proposed=i==0||i==2?zr:i==4?zp:z;
            t.w=GetDistance2Origin(camera,p,proposed,t);
            test(t,a,depth,cost);
        }
    }
};
template<int Width,bool Weak,int Threads=128>
__global__ void __launch_bounds__(Threads) teamUpdate(int iter,int parity,DataPassHelper* h) {
    __shared__ Evidence<Weak> all[Threads/Width];
    Group<Width> g;
    int group=threadIdx.x/Width;
    int z=blockIdx.x*(Threads/Width)+group;
    int w=h->width,hh=h->height;
    int x=z%w,y=z/w;
    if constexpr(!Weak)y=2*y+((x&1)^parity);
    if(y>=hh) return;
    int idx=y*w+x;
    if((h->weak_info_cuda[idx]==WEAK)!=Weak) return;
    int2 p=make_int2(x,y);
    const auto& cam=h->cameras_cuda[0];
    const auto* par=h->params;
    auto& ev=all[group];
    int lane=g.lane,view=lane+1;
    int pos=-1;
    if constexpr(!Weak) pos=par->use_edge ? direction(p,idx,iter,lane,h):coarseDirection(p,lane,h);
    ev.prepare(g,p,idx,h);
    if constexpr(Weak) {
        if(lane<8) {
            auto q=ev.patch[lane+1];
            if(q.x>=0) pos=q.x+q.y*w;
        }
    }
    Ray<Width,Weak> ray{g,&ev,h,p,view,0,0};
    bool active=view<par->num_images;
    float priors=0,weight=0,goodSum=0;
    float cutoff=.8*expf(iter*iter/(-90.f));
    float costs[8];
    int good=0,bad=0;
    unsigned flags=0;
    int chosenPos=pos;
    #pragma unroll 1
    for(int k=0;k<8;k++){
        int j=g.at(pos,k);
        if constexpr(Weak) {
            if(j>=0) {
                priors+=isSet(h->selected_views_cuda[j],lane)?.9f:.1f;
                if(h->weak_info_cuda[j]!=STRONG) j=-1;
            }
        }
        // Preserve the reference's aggregate initializer for invalid entries.
        float value=(k==0 && lane==0)?2.f:0.f;
        if(active && j>=0) value=ev.score(view,h->plane_hypotheses_cuda[j],h);
        if constexpr(!Weak) {
            int alt=g.at(pos,8+k);
            if(alt>=0 && alt!=j) {
                float b=active?ev.score(view,h->plane_hypotheses_cuda[alt],h):0;
                float threshold=.8f*expf(iter*iter/(-90.f));
                int support=__popc(g.vote(active&&value<threshold));
                int other=__popc(g.vote(active&&b<threshold));
                int reject=__popc(g.vote(active&&value>1.2f));
                int fail=__popc(g.vote(active&&b>1.2f));
                if(j<0 || other>support || (other==support && fail<reject)) {value=b;j=alt;}
            }
        }
        if(j>=0) flags|=1u<<k;
        if(lane==k) chosenPos=j;
        costs[k]=value;
        if(value<cutoff){ goodSum+=expf(value*value/(-.18f)); good++; }
        if(value>1.2f) bad++;
    }
    if constexpr(!Weak) {
        int neighbors[]={idx-w,idx+w,idx-1,idx+1};
        #pragma unroll
        for(int j=0;j<4;j++){
            int k=neighbors[j];
            if((flags&(1u<<(2*j))) && unsigned(k)<unsigned(w*hh))
                priors+=isSet(h->selected_views_cuda[k],lane)?.9f:.1f;
        }
    }
    float prob=0;
    if(active && bad<3) prob=(good>2 ? goodSum/good : expf(cutoff*cutoff/(-.32f)))*priors;
    float scale=1.f/g.sum(prob),cdf=0;
    prob*=scale;
    #pragma unroll
    for(int j=0;j<Width;j++) {
        float val=g.at(prob,j);
        if(lane>=j) cdf+=val;
    }
    float prev=g.at(cdf,max(0,lane-1));
    curandState rng=h->rand_states_cuda[idx];
    #pragma unroll
    for(int j=0;j<15;j++) {
        float q=curand_uniform(&rng)-FLT_EPSILON;
        weight+=active && q<cdf && (lane==0 || q>=prev);
    }
    if(active) h->view_weight_cuda[idx*MAX_IMAGES+lane]=uchar(weight);
    unsigned mask=g.vote(weight>0),nextViews=h->selected_views_cuda[idx];
    ray.wt=weight;
    ray.norm=g.sum(weight);
    int best=-1;
    float low=FLT_MAX;
    #pragma unroll 1
    for(int k=0;k<8;k++){
        int at=g.at(chosenPos,k);
        float t=costs[k];
        if constexpr(Weak){
            if(weight>0 && par->geom_consistency)
                t=at>=0?ray.withGeom(h->plane_hypotheses_cuda[at],t):t+par->geom_factor*3.f;
        }
        float value=g.sum(weight>0?weight*t:0.f)/ray.norm;
        if(value<=low) {best=at;low=value;}
    }
    float4 before=h->plane_hypotheses_cuda[idx],a=before;
    float cost=ray.total(a),initial=cost;
    float depth=ComputeDepthfromPlaneHypothesis(cam,a,p);
    if(best>=0 && low<cost) {
        float4 next=h->plane_hypotheses_cuda[best];
        float here=ComputeDepthfromPlaneHypothesis(cam,next,p);
        if(here>=par->depth_min && here<=par->depth_max) {
            a=next;depth=here;cost=low;
            nextViews=mask;
        }
    }
    ray.refine(idx,a,depth,cost,rng);
    if(par->state==REFINE_INIT && !(cost<initial-.1)) { a=before;cost=initial; }
    if constexpr(Weak) {
        float value=weight?strongCost(p,view,a,h):0;
        cost=g.sum(weight*value)/ray.norm;
    }
    if(!lane) {
        h->rand_states_cuda[idx]=rng;
        if constexpr(Weak) {
            h->plane_hypotheses_cuda[idx]=a;
            h->costs_cuda[idx]=cost;
            h->selected_views_cuda[idx]=nextViews;
        } else {
            // Direction 4 in the release reads same-parity data. Snapshot
            // the whole phase by postponing the stores until the next launch.
            h->fit_plane_hypotheses_cuda[idx]=a;
            h->next_costs[idx]=cost;
            h->next_views[idx]=nextViews;
        }
    }
}
__global__ void commitParity(int parity,DataPassHelper* h) {
    int z=blockIdx.x*blockDim.x+threadIdx.x;
    int w=h->width,x=z%w,y=2*(z/w)+((x&1)^parity);
    if(y>=h->height) return;
    int i=y*w+x;
#ifdef IDPE_SPARSE_UPDATE
    if(!idpe::updates::compute(i))return;
#endif
    if(h->weak_info_cuda[i]==WEAK)return;
    h->plane_hypotheses_cuda[i]=h->fit_plane_hypotheses_cuda[i];
    h->costs_cuda[i]=h->next_costs[i];
    h->selected_views_cuda[i]=h->next_views[i];
}
template<bool Weak>
inline void launchTeam(int n,int iter,int parity,int views,DataPassHelper* h){
    if(views<=16) teamUpdate<16,Weak><<<(n+7)/8,128>>>(iter,parity,h);
    else teamUpdate<32,Weak><<<(n+3)/4,128>>>(iter,parity,h);
    if constexpr(!Weak) commitParity<<<(n+255)/256,256>>>(parity,h);
}
}
