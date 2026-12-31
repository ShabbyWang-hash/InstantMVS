// Two plane warps against a single reference patch, in one thread. Source
// image descriptors are warp-uniform. All support, weights and variance gates
// are unchanged. The two projected domains may have different border masks.
#pragma once
namespace idpe {
struct RStats {float w=0,x=0,xx=0;};
struct YStats {
    float y=0,yy=0,xy=0;
    __device__ __forceinline__ void append(float v,float weight,float wx){
        y+=weight*v;yy+=weight*v*v;xy+=wx*v;
    }
    __device__ __forceinline__ void add(YStats t){y+=t.y;yy+=t.yy;xy+=t.xy;}
    __device__ __forceinline__ float value(float inv,float mean,float var)const{
        float m=y*inv,v=yy*inv-m*m;
        if(v<1e-5f || var<1e-5f)return 2.f;
        return fmaxf(0.f,fminf(2.f,1.f-(xy*inv-mean*m)/sqrtf(var*v)));
    }
};
struct TwoPatches {
    Projective a,b;
    cudaTextureObject_t ref,src;
    float center;
    template<int N>
    __device__ __forceinline__ float2 evaluate(int x,int y,int stride,bool first,bool second) const {
        if(first) RECORD_TAPS(N==6?0:1,N*N);
        if(second) RECORD_TAPS(N==6?0:1,N*N);
        RStats r;
        YStats A,B;
        #pragma unroll 1
        for(int i=0;i<N;i++) {
            int dx=(N==6?2*i-5:i-1)*stride;
            RStats row;
            YStats ra,rb;
            #pragma unroll
            for(int j=0;j<N;j++) {
                int dy=(N==6?2*j-5:j-1)*stride;
                float l=tex2D<float>(ref,x+dx+.5f,y+dy+.5f);
                float w=ComputeBilateralWeight(dx,dy,l,center,5.f,3.f);
                float wl=w*l;
                row.x+=wl;row.xx+=wl*l;row.w+=w;
                if(first){
                    auto q=a.at(x+dx,y+dy);
                    ra.append(tex2D<float>(src,q.x+.5f,q.y+.5f),w,wl);
                }
                if(second){
                    auto q=b.at(x+dx,y+dy);
                    rb.append(tex2D<float>(src,q.x+.5f,q.y+.5f),w,wl);
                }
            }
            A.add(ra);B.add(rb);
            r.x+=row.x;r.xx+=row.xx;r.w+=row.w;
        }
        float inv=1.f/r.w,mean=r.x*inv,var=r.xx*inv-mean*mean;
        return make_float2(A.value(inv,mean,var),B.value(inv,mean,var));
    }
};
__device__ __forceinline__ float2 twoCosts(int2 p,int view,int slot0,int slot1,DataPassHelper* h) {
    auto& pair=g_pair[view];
    const auto& cam=h->cameras_cuda[0];
    int w=h->width,height=h->height;
    TwoPatches ev{};
    bool first=slot0>=0,second=slot1>=0 && slot1!=slot0;
    if(first) {
        ev.a=transform(effectivePlane(h->plane_hypotheses_cuda[slot0],cam),pair);
        first=!ev.a.outside(p.x,p.y,w,height);
    }
    if(second) {
        ev.b=transform(effectivePlane(h->plane_hypotheses_cuda[slot1],cam),pair);
        second=!ev.b.outside(p.x,p.y,w,height);
    }
    float2 result=make_float2(2,2);
    if(!first && !second)return result;
    int i=p.y*w+p.x;
    ev.ref=g_pair[0].image;ev.src=pair.image;
    ev.center=tex2D<float>(ev.ref,p.x+.5f,p.y+.5f);
    int stride=h->radius_cuda[i]/5;
    float2 cc=stride?ev.evaluate<6>(p.x,p.y,stride,first,second):result;
    float costA=0,costB=0;
    int countA=0,countB=0;
    #pragma unroll 1
    for(int k=1;k<9;k++){
        auto pt=h->neighbours_cuda[i*NEIGHBOUR_NUM+k];
        if(pt.x<0 || pt.y<0)continue;
        bool insideA=first && !ev.a.outside(pt.x,pt.y,w,height);
        bool insideB=second && !ev.b.outside(pt.x,pt.y,w,height);
        bool selected=(!insideA || !insideB) && isSet(h->selected_views_cuda[pt.x+pt.y*w],view-1);
        float2 scores=make_float2(2,2);
        if(insideA || insideB)scores=ev.evaluate<3>(pt.x,pt.y,5,insideA,insideB);
        if(insideA || selected){costA+=insideA?scores.x:2.f;countA++;}
        if(insideB || selected){costB+=insideB?scores.y:2.f;countB++;}
    }
    if(first)result.x=countA?.25f*cc.x+.75f*fminf(2.f,costA/countA):cc.x;
    if(second)result.y=countB?.25f*cc.y+.75f*fminf(2.f,costB/countB):cc.y;
    if(slot0==slot1)result.y=result.x;
    return result;
}
}
