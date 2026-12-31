// One warp or half warp per ray. Use one set of reference statistics across source
// cameras and all disparities. The local update reuses the center sweep.
// The extreme samples at +/-30 are dead: the outermost tested local minimum
// is at +/-28, and it reads only its immediate neighbors.
#pragma once
#include "byte.cuh"
struct ProbeRef {
    float w[36],wx[36];
    float mean,var,inv;
    float costs[61];
};
template<int Width>
__device__ __forceinline__ void prepareRef(ProbeRef& r,int2 p,int lane,unsigned mask) {
    auto tex=g_pair[0].image;
    float center=chart_sampling::luma(tex,p.x+.5f,p.y+.5f);
    float rowW=0,rowX=0,rowXX=0;
    if(lane<6) {
        int dx=2*lane-5;
        #pragma unroll
        for(int j=0;j<6;j++) {
            int dy=2*j-5;
            float a=chart_sampling::luma(tex,chart_sampling::x(p.x,dx)+.5f,chart_sampling::y(p.y,dy)+.5f);
            float k=ComputeBilateralWeight(dx,dy,a,center,5.f,3.f);
            rowW+=k; rowX+=k*a; rowXX+=k*a*a;
            r.w[6*lane+j]=k;
            r.wx[6*lane+j]=k*a;
        }
    }
    float W=0,X=0,XX=0;
    #pragma unroll
    for(int i=0;i<6;i++) {
        W+=__shfl_sync(mask,rowW,i,Width);
        X+=__shfl_sync(mask,rowX,i,Width);
        XX+=__shfl_sync(mask,rowXX,i,Width);
    }
    if(lane==0) {
        float inv=1.f/W,x=X*inv;
        r.mean=x; r.var=XX*inv-x*x; r.inv=inv;
    }
    __syncwarp(mask);
}
// Layout zero is the prior implementation. Positive values give the number
// of rows in a compile-time batch, reading one common array of views.
// Negative values retain the separate source handles at the same unroll.
template<int Layout=0>
__device__ __forceinline__ float probeNCC(const ProbeRef& r,int2 p,float3 pi,int view,const DataPassHelper* h) {
    const auto& src=g_pair[view];
    auto H=transform(pi,src);
    if(H.outside(p.x,p.y,h->width,h->height) || r.var<1e-5f) return 2.f;
    RECORD_TAPS(5,36);
    float Y=0,YY=0,XY=0;
    constexpr int rows=Layout==0?1:Layout<0?-Layout:Layout;
    auto array=Layout>0?h->layered:cudaTextureObject_t(0);
    int layer=Layout>0?h->layer_indices[view]:0;
    #pragma unroll rows
    for(int i=0;i<6;i++){
        float y=0,yy=0,xy=0;
        #pragma unroll
        for(int j=0;j<6;j++){
            float2 q=H.at(chart_sampling::x(p.x,2*i-5),chart_sampling::y(p.y,2*j-5));
            float v=array?idpe::layeredLuma(array,q.x+.5f,q.y+.5f,layer)
                         :chart_sampling::luma(src.image,q.x+.5f,q.y+.5f);
            float w=r.w[i*6+j];
            y+=w*v; yy+=w*v*v; xy+=r.wx[i*6+j]*v;
        }
        Y+=y; YY+=yy; XY+=xy;
    }
    float b=Y*r.inv,vy=YY*r.inv-b*b;
    if(vy<1e-5f) return 2.f;
    return fmaxf(0.f,fminf(2.f,1.f-(XY*r.inv-r.mean*b)/sqrtf(r.var*vy)));
}
struct ProbeCost {float peak,local;};
template<int Layout=0>
__device__ __forceinline__ ProbeCost evaluateProbe(const ProbeRef& r,int2 p,float4 normal,
                 float z,unsigned selected,const uchar* weights,float weightSum,DataPassHelper* h) {
    const auto& c=h->cameras_cuda[0];
    normal.w=GetDistance2Origin(c,p,z,normal);
    float3 pi=effectivePlane(normal,c);
    float peak=0.f,local=0.f;
    while(selected) {
        int j=__ffs(selected);
        selected&=selected-1;
        int w=weights[j-1];
        if(!w) continue;
        float photo=probeNCC<Layout>(r,p,pi,j,h);
        float geom=h->params->geom_consistency ? h->params->geom_factor*ComputeGeomConsistencyCost(p,j,normal,h) : 0.f;
        peak+=(photo+geom)*w;
        // The original local loop adds photometric and geometric terms separately.
        local+=photo*w;
        local+=geom*w;
    }
    return {peak/weightSum,local/weightSum};
}
template<int Width>
__device__ __forceinline__ void minIndex(float& a,int& i,unsigned mask) {
    #pragma unroll
    for(int b=Width/2;b>=1;b>>=1) {
        float t=__shfl_down_sync(mask,a,b,Width);
        int j=__shfl_down_sync(mask,i,b,Width);
        if(t<a || (t==a && j<i)) {a=t; i=j;}
    }
}
template<int Warps,int Width=32,int Layout=0>
__global__ void probeAndRefine(DataPassHelper* h) {
    __shared__ ProbeRef cache[Warps];
    static_assert(Width==16 || Width==32);
    constexpr int reach=Width/2-1;
    int i=blockIdx.x*Warps+threadIdx.y;
    unsigned mask=(~0u>>(32-Width))<<((threadIdx.y*Width)%32);
    int lane=threadIdx.x,w=h->width,hh=h->height;
    if(i>=w*hh) return;
#ifdef IDPE_SPARSE_UPDATE
    if(!idpe::updates::compute(i))return;
#endif
    int2 p=make_int2(i%w,i/w);
    bool margin=p.x<6||p.y<6||p.x>=w-6||p.y>=hh-6;
    const auto& c=h->cameras_cuda[0];
    unsigned selected=h->selected_views_cuda[i]&((1u<<(h->params->num_images-1))-1);
    float4 normal=TransformNormal2RefCam(c,h->plane_hypotheses_cuda[i]);
    float origin=normal.w;
    if(!selected || !origin) {
        if(!lane)h->weak_info_cuda[i]=UNKNOWN;
        return;
    }
    auto weights=h->view_weight_cuda+MAX_IMAGES*i;
    float base=0,weightSum=0;
    if(!lane) for(unsigned mask=selected;mask;mask&=mask-1) {
        int j=__ffs(mask);
        const auto& b=h->cameras_cuda[j];
        float x=c.c[0]-b.c[0],y=c.c[1]-b.c[1],z=c.c[2]-b.c[2];
        base+=sqrtf(x*x+y*y+z*z);
        weightSum+=weights[j-1];
    }
    weightSum=__shfl_sync(mask,weightSum,0,Width);
    if(!weightSum) {
        if(!lane) h->weak_info_cuda[i]=margin?UNKNOWN:WEAK;
        return;
    }
    base=__shfl_sync(mask,base,0,Width)/__popc(selected);
    float fb=chart_sampling::focal(c.K[0])*base,disp=fb/origin;
    auto& ref=cache[threadIdx.y];
    prepareRef<Width>(ref,p,lane,mask);
    int offset=lane-reach;
    float z=lane==Width-1?origin:fb/(disp+offset);
    bool in=lane==Width-1 || (z>=h->params->depth_min && z<=h->params->depth_max);
    ProbeCost a={2,2};
    if(in) a=evaluateProbe<Layout>(ref,p,normal,z,selected,weights,weightSum,h);
    if(lane<Width-1) ref.costs[offset+30]=fminf(2.f,a.peak);
    float now=__shfl_sync(mask,a.peak,Width-1,Width);
    int best=lane;
    float local=(abs(offset)<=5 && in)?a.local:2.f;
    minIndex<Width>(local,best,mask);
    float bz=__shfl_sync(mask,z,best,Width);
    if(!lane && local<2.f && now-local>.1)h->plane_hypotheses_cuda[i].w=bz;
    __syncwarp(mask);
    if(margin){ if(!lane)h->weak_info_cuda[i]=UNKNOWN; return; }
    int radius=h->params->weak_peak_radius;
    // Reject as weak when no central, sufficiently cheap local minimum
    // exists. No cost outside the allowed interval can rescue such a ray.
    int j=30+offset;
    bool viable=abs(offset)<=radius && ref.costs[j]<=.5f &&
        ref.costs[j-1]>ref.costs[j] && ref.costs[j+1]>ref.costs[j];
    if(!__any_sync(mask,viable)){
        if(!lane)h->weak_info_cuda[i]=WEAK;
        return;
    }
    constexpr int outside=29-reach;
    #pragma unroll 1
    for(int slot=lane;slot<2*outside;slot+=Width) {
        int far=slot<outside ? slot-29 : slot-outside+reach+1;
        float depth=fb/(disp+far);
        float cost=2;
        if(depth>=h->params->depth_min && depth<=h->params->depth_max)
            cost=evaluateProbe<Layout>(ref,p,normal,depth,selected,weights,weightSum,h).peak;
        ref.costs[30+far]=fminf(2.f,cost);
    }
    __syncwarp(mask);
    if(!lane) {
        int peakCount=0,minPeak=0;
        unsigned long long peaks=0;
        float low=2;
        for(int k=2;k<=58;k++) {
            float value=ref.costs[k];
            if(value<ref.costs[k-1] && value<ref.costs[k+1]) {
                peaks|=1ull<<k;
                peakCount++;
                if(value<low){minPeak=k;low=value;}
            }
        }
        int state=WEAK;
        if(abs(minPeak-30)<=radius && low<=.5f) {
            if(peakCount==1) state=low<=.15f?STRONG:WEAK;
            else {
                float v=0;
                for(peaks&=~(1ull<<minPeak);peaks;peaks&=peaks-1){
                    float diff=ref.costs[__ffsll(peaks)-1]-low;
                    v+=diff*diff;
                }
                if(sqrtf(v)/(peakCount-1)>.2f) state=STRONG;
            }
        }
        h->weak_info_cuda[i]=state;
    }
}
