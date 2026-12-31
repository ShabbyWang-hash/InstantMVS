// A proposal can have 8 remote 3x3 patches. Split those patches between
// two or four lanes. All eight proposal rows still project to the same
// camera together. Accumulate the final sums in stencil order.
#pragma once
namespace idpe {
template<int Parts> struct Stripes {
    static_assert(Parts==2 || Parts==4);
    static constexpr int step=32/Parts,cols=4/Parts;
    int part,lane,base;
    __device__ __forceinline__ Stripes(MatrixLane m):
        part(m.col/cols),lane(m.lane),base(m.lane%step){}
    __device__ __forceinline__ float at(float val,int k)const{
        return __shfl_sync(~0u,val,base+k*step);
    }
    template<class E>
    __device__ __forceinline__ float central(const E& e,Projective H,cudaTextureObject_t single,
                        cudaTextureObject_t layer,int image,bool live)const{
        auto a=e.patch[0];
        int s=e.stride;
        bool use=live && s && !(a.var<1e-5f);
        if(!__any_sync(~0u,use))return 2.f;
        float Y=0,YY=0,XY=0;
        #pragma unroll
        for(int start=0;start<6;start+=Parts){
            int row=start+part;
            float b=0,bb=0,ab=0;
            if(use && row<6){
                RECORD_TAPS(3,6);
                #pragma unroll
                for(int j=0;j<6;j++){
                    int n=row*6+j;
                    float w=e.w[n],wx=e.wx[n];
                    float2 q=H.at(a.x+(2*row-5)*s,a.y+(2*j-5)*s);
                    float value=layer?layeredLuma(layer,q.x+.5f,q.y+.5f,image):
                                tex2D<float>(single,q.x+.5f,q.y+.5f);
                    b+=w*value;bb+=w*value*value;ab+=wx*value;
                }
            }
            #pragma unroll
            for(int k=0;k<Parts && start+k<6;k++){
                Y+=at(b,k);YY+=at(bb,k);XY+=at(ab,k);
            }
        }
        float mean=Y*a.inv,var=YY*a.inv-mean*mean;
        if(!use || var<1e-5f)return 2.f;
        return fmaxf(0.f,fminf(2.f,1.f-(XY*a.inv-a.mean*mean)/sqrtf(a.var*var)));
    }
    template<class E>
    __device__ __forceinline__ float score(const E& e,const DataPassHelper* h,
                            int j,float3 pi,bool active)const{
        auto& pair=g_pair[j];
        auto H=transform(pi,pair);
        int w=h->width,height=h->height;
        bool live=active && !H.outside(e.patch[0].x,e.patch[0].y,w,height);
        if(!__any_sync(~0u,live))return 2.f;
        auto image=h->layer_indices[j];
        float main=central(e,H,pair.image,h->layered,image,live);
        float total=0;
        int n=0;
        #pragma unroll 1
        for(int start=1;start<=8;start+=Parts){
            int k=start+part;
            int x=e.patch[k].x,y=e.patch[k].y;
            float b=-1;
            if(live && x>=0){
                if(!H.outside(x,y,w,height)){
                    b=e.template scorePatch<3>(k,5,H,pair.image,image,h->layered);
                }else if(isSet(h->selected_views_cuda[x+y*w],j-1))b=2.f;
            }
            #pragma unroll
            for(int a=0;a<Parts;a++){
                float v=at(b,a);
                if(v>=0){total+=v;n++;}
            }
        }
        return n?.25f*main+.75f*fminf(2.f,total/n):main;
    }
    template<class E>
    __device__ __forceinline__ void matrix(MatrixLane m,Group<32> g,const E& e,DataPassHelper* h,
                                   int pos,float4 plane,int source,int count,float* result)const{
        auto pi=effectivePlane(plane,h->cameras_cuda[0]);
        #pragma unroll
        for(int i=0;i<4;i++)result[i]=(!i&&!m.col&&!m.row)?2.f:0.f;
        #pragma unroll 1
        for(int start=0;start<count;start+=cols){
            int j=start+m.col%cols;
            bool valid=pos>=0 && j<count;
            float q=score(e,h,j+1,pi,valid && lane==source);
            q=g.at(q,source);
            #pragma unroll
            for(int t=0;t<4;t++)if(valid && m.index(t)==j)result[t]=q;
        }
    }
};
}
