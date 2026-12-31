// Exact eight-direction edge and support distances. A word is 32 pixels
// along one row, column or diagonal. Label search can pass through zeros
// and other labels. Only -1 stops it. Check likely matches in reverse order.
#pragma once
#include "common.h"
namespace idpe::axis {
struct Word {
    unsigned edge,stop,positive,tags;
};
__device__ __forceinline__ unsigned tag(int label){
    return 1u<<((unsigned(label)*0x9e3779b9u)>>27);
}
template<int D> struct Line {
    int w,h;
    static constexpr int slope=D==2?1:D==3?-1:0;
    __device__ __host__ int span()const{return D==0?h:w;}
    __device__ __host__ int length()const{return (span()+31)/32;}
    __device__ __host__ int rows()const{return D==0?w:D==1?h:w+h-1;}
    __device__ int t(int x,int y)const{return D==0?y:x;}
    __device__ int base(int line)const{return line-(D==2?w-1:0);}
    __device__ int id(int x,int y)const{return D==0?x:y-slope*x+(D==2?w-1:0);}
    __device__ int other(int line,int t)const{return base(line)+slope*t;}
    __device__ int index(int line,int t)const{return D==0?line+t*w:t+w*other(line,t);}
    __device__ short2 point(int line,int t)const{
        if(t<0)return make_short2(-1,-1);
        return D==0?make_short2(line,t):make_short2(t,other(line,t));
    }
    __device__ int first(int line)const{
        return D==2?max(0,-base(line)):D==3?max(0,base(line)-h+1):0;
    }
    __device__ int last(int line)const{
        return D==2?min(w-1,h-1-base(line)):D==3?min(w-1,base(line)):span()-1;
    }
};
template<int D>
__global__ void describe(Line<D> a,int num,const uchar* edges,const int* labels,Word* out) {
    int i=blockIdx.x*blockDim.y+threadIdx.y;
    if(i>=num)return;
    int line=i/a.length(),t=(i%a.length())*32+threadIdx.x;
    int j=a.index(line,t);
    bool inside=t>=a.first(line) && t<=a.last(line);
    bool edge=inside && edges[j];
    int v=inside ? labels[j]:-1;
    Word z;
    z.edge=__ballot_sync(~0u,edge);
    z.stop=__ballot_sync(~0u,v==-1);
    z.positive=__ballot_sync(~0u,v>0);
    z.tags=__reduce_or_sync(~0u,v>0?tag(v):0u);
    if(!threadIdx.x)out[i]=z;
}
template<int D,bool Up>
__device__ __forceinline__ void search(Line<D> a,const Word* words,int line,int t,int v,
                                         const int* labels,short2* edge,short2* bound) {
    int end=Up?a.last(line):a.first(line);
    int pos=-1,last=end;
    bool need=v>0;
    constexpr int sign=Up?1:-1;
    unsigned select=Up ? ~(1u<<(t&31) | ((1u<<(t&31))-1u)) : (1u<<(t&31))-1u;
    #pragma unroll 1
    for(int j=t/32;Up?j<=end/32:j>=end/32;j+=sign){
        auto q=words[j];
        unsigned e=q.edge&select,b=q.stop&select;
        if(pos<0 && e)pos=j*32+(Up?__ffs(e)-1:31-__clz(e));
        if(need && b){
            last=j*32+(Up?__ffs(b)-1:31-__clz(b))-sign;
            need=false;
        }
        if(!need && pos>=0)break;
        select=~0u;
    }
    *edge=a.point(line,pos);
    if(v<=0)return;
    int winner=-1;
    if(Up?last>t:last<t){
        unsigned test=tag(v);
        unsigned valid=Up ? (~0u>>(31-(last&31))):(~0u<<(last&31));
        #pragma unroll 1
        for(int j=last/32;Up?j>=t/32:j<=t/32;j-=sign){
            auto q=words[j];
            unsigned mask=q.positive&valid;
            if(j==t/32)mask&=Up ? (~0u^(~0u>>(31-(t&31)))):((1u<<(t&31))-1u);
            if(q.tags&test){
                while(mask){
                    int k=Up?31-__clz(mask):__ffs(mask)-1;
                    int u=32*j+k;
                    if(labels[a.index(line,u)]==v){winner=u;break;}
                    mask^=1u<<k;
                }
            }
            if(winner>=0)break;
            valid=~0u;
        }
    }
    *bound=a.point(line,winner);
}
template<int D>
__global__ void decode(Line<D> axis,const Word* words,DataPassHelper* h){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=axis.w*axis.h)return;
    int x=i%axis.w,y=i/axis.w;
    int row=axis.id(x,y),t=axis.t(x,y);
    int v=h->weak_info_cuda[i]==WEAK?h->label_cuda[i]:0;
    auto* edge=h->edge_neigh_cuda+8*i+2*D;
    auto* bound=h->label_boundary_cuda+8*i+2*D;
    auto* data=words+row*axis.length();
    search<D,false>(axis,data,row,t,v,h->label_cuda,edge,bound);
    search<D,true>(axis,data,row,t,v,h->label_cuda,edge+1,bound+1);
}
template<int D>
inline void batch(int w,int h,Word* tmp,DataPassHelper* info,const DataPassHelper& host){
    Line<D> a{w,h};
    int words=a.rows()*a.length();
    describe<<<(words+3)/4,dim3(32,4)>>>(a,words,host.edge_cuda,host.label_cuda,tmp);
    decode<<<(w*h+127)/128,128>>>(a,tmp,info);
}
__global__ void density(DataPassHelper* h) {
    // The released 11x11 label density is integer division. Only a complete
    // neighborhood of zeros makes it nonzero.
    constexpr int w=32,hg=8,r=5,W=w+2*r,H=hg+2*r;
    __shared__ unsigned char tile[W*H];
    int x0=blockIdx.x*w,y0=blockIdx.y*hg;
    int x=x0+threadIdx.x,y=y0+threadIdx.y;
    for(int j=threadIdx.x+w*threadIdx.y;j<W*H;j+=w*hg){
        int u=x0+j%W-r,v=y0+j/W-r,i=u+v*h->width;
        bool ok=unsigned(u)<unsigned(h->width) && unsigned(v)<unsigned(h->height);
        tile[j]=ok?(int(h->edge_cuda[i]!=0)+2*int(h->label_cuda[i]!=0)):0;
    }
    __syncthreads();
    if(x>=h->width || y>=h->height)return;
    int total=(min(x+r,h->width-1)-max(0,x-r)+1)*(min(y+r,h->height-1)-max(0,y-r)+1);
    int hit=0,nonzero=0;
    #pragma unroll
    for(int j=0;j<11;j++){
        #pragma unroll
        for(int k=0;k<11;k++){
            int v=tile[(threadIdx.y+j)*W+threadIdx.x+k];
            hit+=v&1;nonzero|=v;
        }
    }
    float ratio=(nonzero&2)?float(hit)/total:1.f;
    h->complex_cuda[x+y*h->width]=1.0f/(1.0f+exp(-25.0*(ratio-0.35)));
}
inline bool canUse(int w,int h){
    Line<2> diag{w,h};
    return diag.length()*diag.rows()<=w*h;
}
inline void indexed(const DataPassHelper& d,DataPassHelper* info,float4* temp) {
    auto* q=reinterpret_cast<Word*>(temp);
    int w=d.width,h=d.height;
    if(!canUse(w,h))throw std::runtime_error("small aspect ratio needs scalar rays");
    batch<0>(w,h,q,info,d);
    batch<1>(w,h,q,info,d);
    batch<2>(w,h,q,info,d);
    batch<3>(w,h,q,info,d);
    density<<<dim3((w+31)/32,(h+7)/8),dim3(32,8)>>>(info);
    CUDA(cudaGetLastError());
}
}
