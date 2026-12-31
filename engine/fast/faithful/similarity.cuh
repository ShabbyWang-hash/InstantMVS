#include "chart_sampling.cuh"
// Reuse the view pair's transform across every hypothesis and every tap.
// Compiled into core.cuh after its original routines. This path is specific to
// the released strong 6x6 and support 3x3 stencils (sigma_s=5, sigma_I=3).
#pragma once
struct WarpPair {
    float3 col[3], translation;
    cudaTextureObject_t image;
#ifdef IDPE_FEEDBACK
    float3 epipole;
#endif
};
__device__ WarpPair g_pair[MAX_IMAGES];
__global__ void cacheWarps(const DataPassHelper* h) {
    int j=threadIdx.x;
    if(j>=h->params->num_images) return;
    const Camera& a=h->cameras_cuda[0];
    const Camera& b=h->cameras_cuda[j];
    // H = K_b R_b R_a^T inv(K_a) + K_b R_b (C_a-C_b) * pi^T
    // where pi^T is the inverse depth plane on homogeneous reference pixels.
    float R[3][3],T[3];
    float dc[3];
    #pragma unroll
    for(int k=0;k<3;k++){
        dc[k]=-(a.R[k]*a.t[0]+a.R[k+3]*a.t[1]+a.R[k+6]*a.t[2])
              +(b.R[k]*b.t[0]+b.R[k+3]*b.t[1]+b.R[k+6]*b.t[2]);
    }
    #pragma unroll
    for(int r=0;r<3;r++) {
        #pragma unroll
        for(int k=0;k<3;k++) {
            R[r][k]=b.R[r*3]*a.R[k*3]+b.R[r*3+1]*a.R[k*3+1]+b.R[r*3+2]*a.R[k*3+2];
        }
        T[r]=b.R[r*3]*dc[0]+b.R[r*3+1]*dc[1]+b.R[r*3+2]*dc[2];
        R[r][2]-=R[r][0]*a.K[2]/a.K[0]+R[r][1]*a.K[5]/a.K[4];
        R[r][0]/=a.K[0]; R[r][1]/=a.K[4];
    }
    WarpPair& q=g_pair[j];
    #pragma unroll
    for(int k=0;k<3;k++){
        q.col[k]=make_float3(b.K[0]*R[0][k]+b.K[2]*R[2][k],b.K[4]*R[1][k]+b.K[5]*R[2][k],R[2][k]);
    }
    q.translation=make_float3(b.K[0]*T[0]+b.K[2]*T[2],b.K[4]*T[1]+b.K[5]*T[2],T[2]);
    q.image=h->texture_objects_cuda->images[j];
#ifdef IDPE_FEEDBACK
    float x=a.R[0]*b.c[0]+a.R[1]*b.c[1]+a.R[2]*b.c[2]+a.t[0];
    float y=a.R[3]*b.c[0]+a.R[4]*b.c[1]+a.R[5]*b.c[2]+a.t[1];
    float z=a.R[6]*b.c[0]+a.R[7]*b.c[1]+a.R[8]*b.c[2]+a.t[2];
    q.epipole=make_float3(a.K[0]*x+a.K[2]*z,a.K[4]*y+a.K[5]*z,z);
#endif
}
__device__ __forceinline__ float3 effectivePlane(float4 plane,const Camera& c) {
    float s=-1.0f/plane.w;
    float x=plane.x/c.K[0], y=plane.y/c.K[4];
    return make_float3(s*x,s*y,s*(plane.z-x*c.K[2]-y*c.K[5]));
}
struct Projective {
    float3 a,b,c;
    __device__ __forceinline__ static float3 col(float3 p,float3 t,float q){
        return make_float3(p.x+t.x*q,p.y+t.y*q,p.z+t.z*q);
    }
    __device__ __forceinline__ float2 at(chart_sampling::Pos x,chart_sampling::Pos y) const {
#ifdef IDPE_ORDER_PROJECT
        // Keep the rounded product and FMA operands identical even when
        // the producer and consumer schedules unroll different axes.
        float z=__fadd_rn(__fmaf_rn(b.z,y,__fmul_rn(a.z,x)),c.z);
        float u=__fadd_rn(__fmaf_rn(b.x,y,__fmul_rn(a.x,x)),c.x);
        float v=__fadd_rn(__fmaf_rn(b.y,y,__fmul_rn(a.y,x)),c.y);
        return make_float2(__fdividef(u,z),__fdividef(v,z));
#else
        float z=a.z*x+b.z*y+c.z;
        return make_float2((a.x*x+b.x*y+c.x)/z,(a.y*x+b.y*y+c.y)/z);
#endif
    }
    __device__ __forceinline__ bool outside(int x,int y,int w,int h) const {
        float2 p=at(x,y);
        return p.x<0 || p.x>=w || p.y<0 || p.y>=h;
    }
};
__device__ __forceinline__ Projective transform(float3 pi,const WarpPair& pair) {
    return {Projective::col(pair.col[0],pair.translation,pi.x),
            Projective::col(pair.col[1],pair.translation,pi.y),
            Projective::col(pair.col[2],pair.translation,pi.z)};
}
struct Moments {
    float a=0,b=0,aa=0,bb=0,ab=0,w=0;
    __device__ __forceinline__ void sample(float x,float y,float k) {
        a+=k*x; aa+=k*x*x; b+=k*y; bb+=k*y*y; ab+=k*x*y; w+=k;
    }
    __device__ __forceinline__ void add(const Moments& q) {
        a+=q.a; b+=q.b; aa+=q.aa; bb+=q.bb; ab+=q.ab; w+=q.w;
    }
    __device__ __forceinline__ float cost() const {
        float inv=1.f/w, x=a*inv,y=b*inv;
        float vx=aa*inv-x*x,vy=bb*inv-y*y;
        if(vx<1e-5f || vy<1e-5f) return 2;
        return fmaxf(0.f,fminf(2.f,1.f-(ab*inv-x*y)/sqrtf(vx*vy)));
    }
};
template<int N>
__device__ __forceinline__ float bilateralPatch(int px,int py,int stride,
                float center,const Projective& H,cudaTextureObject_t ref,cudaTextureObject_t src) {
    RECORD_TAPS(N==6?0:1,N*N);
    Moments patch;
    #pragma unroll 1
    for(int i=0;i<N;i++){
        int dx=(N==6?2*i-5:i-1)*stride;
        Moments row;
        #pragma unroll
        for(int j=0;j<N;j++){
            int dy=(N==6?2*j-5:j-1)*stride;
            auto x=chart_sampling::x(px,dx),y=chart_sampling::y(py,dy);
            float a=chart_sampling::luma(ref,x+.5f,y+.5f);
            float2 q=H.at(x,y);
            float b=chart_sampling::luma(src,q.x+.5f,q.y+.5f);
            float weight=ComputeBilateralWeight(dx,dy,a,center,5.f,3.f);
            row.sample(a,b,weight);
        }
        patch.add(row);
    }
    return patch.cost();
}
__device__ __forceinline__ float strongCostAt(int2 p,float3 pi,int j,const DataPassHelper* h) {
    const auto& src=g_pair[j];
    auto H=transform(pi,src);
    if(H.outside(p.x,p.y,h->width,h->height)) return 2.f;
    auto ref=g_pair[0].image;
    float center=chart_sampling::luma(ref,p.x+.5f,p.y+.5f);
    return bilateralPatch<6>(p.x,p.y,1,center,H,ref,src.image);
}
__device__ __forceinline__ float strongCost(int2 p,int j,float4 plane,const DataPassHelper* h) {
    return strongCostAt(p,effectivePlane(plane,h->cameras_cuda[0]),j,h);
}
__device__ __forceinline__ float weakCost(int2 p,int j,float4 plane,const DataPassHelper* h) {
    const int width=h->width,height=h->height,idx=p.x+p.y*width;
    const auto& src=g_pair[j];
    auto H=transform(effectivePlane(plane,h->cameras_cuda[0]),src);
    if(H.outside(p.x,p.y,width,height)) return 2.f;
    int r=h->radius_cuda[idx];
    auto ref=g_pair[0].image;
    float center=chart_sampling::luma(ref,p.x+.5f,p.y+.5f);
    float cc=r ? bilateralPatch<6>(p.x,p.y,r/5,center,H,ref,src.image) : 2.f;
    float total=0;
    int valid=0;
    #pragma unroll 1
    for(int k=1;k<NEIGHBOUR_NUM;k++){
        const short2 q=GetNeighbourPoint(p,k,h);
        if(q.x<0||q.y<0) continue;
        if(H.outside(q.x,q.y,width,height)){
            if(isSet(h->selected_views_cuda[q.x+q.y*width],j-1)){ total+=2.f;valid++; }
        } else {
            total+=bilateralPatch<3>(q.x,q.y,5,center,H,ref,src.image);
            valid++;
        }
    }
    return valid?.25f*cc+.75f*fminf(2.f,total/valid):cc;
}
