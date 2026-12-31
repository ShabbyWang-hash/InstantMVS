// Score the same inverse-depth plane on three calibrated image grids.
// Each warp owns one quarter-resolution ray. Lanes form eight proposal
// rows by four sources. All rows read the same centered reference patch.
#include "ncc.cuh"
namespace idpe::adaptive {
namespace {
constexpr int taps=36;
constexpr unsigned all=0xffffffffu;
struct Patches {
    float weight[3*taps],templateValue[3*taps];
    float inv[3],variance[3];
};
GD float sum(float x){
    #pragma unroll
    for(int j=16;j;j>>=1)x+=__shfl_xor_sync(all,x,j);
    return x;
}
GD int dx(int i){return 2*(i%6)-5;}
GD int dy(int i){return 2*(i/6)-5;}
GD float center(int x,float scale){return (x+.5f)*scale-.5f;}
template<int Layer>
GD void prepare(Patches& a,Ray r,Geometry image){
    constexpr float scale=Layer==0?4.f:Layer==1?1.f:.25f;
    int lane=threadIdx.x;
    float x=center(r.x,scale),y=center(r.y,scale);
    float ref=image.gray(r.ref,x,y);
    float mass=0,mu=0,m2=0;
    #pragma unroll
    for(int j=0;j<taps;j+=32){
        int i=lane+j;
        if(i<taps){
            int u=dx(i),v=dy(i);
            float d=image.gray(r.ref,x+u,y+v)-ref;
            float w=__expf(-.02f*sqrtf(float(u*u+v*v))-fabsf(d)*(1.f/18));
            mass+=w;mu+=w*d;m2+=w*d*d;
            a.weight[Layer*taps+i]=w;
            a.templateValue[Layer*taps+i]=d;
        }
    }
    float inv=1.f/sum(mass),avg=sum(mu)*inv;
    float energy=fmaxf(0.f,sum(m2)-sqr(avg)/inv);
    float scaleX=rsqrtf(fmaxf(energy,1.e-6f));
    if(!lane){a.inv[Layer]=inv;a.variance[Layer]=energy*inv;}
    #pragma unroll
    for(int j=0;j<taps;j+=32){
        int i=lane+j,k=Layer*taps+i;
        if(i<taps)a.templateValue[k]=(a.templateValue[k]-avg)*a.weight[k]*scaleX;
    }
}
template<int Layer>
GD float correlation(const Patches& a,Geometry image,Warp H,int other){
    if(a.variance[Layer]<1e-6f)return 0;
    constexpr float s=Layer==0?4.f:Layer==1?1.f:.25f;
    float z=H.h.z,offset=.5f*(s-1.f);
    H.h.x=s*H.h.x+offset*z;H.h.y=s*H.h.y+offset*z;
    H.a.z/=s;H.b.z/=s;
    H.a.x+=offset*H.a.z;H.a.y+=offset*H.a.z;
    H.b.x+=offset*H.b.z;H.b.y+=offset*H.b.z;
    float base=image.grayAt(other,H.h);
    float b=0,bb=0,ab=0;
    #pragma unroll 6
    for(int i=0;i<taps;i++){
        float v=image.grayAt(other,H.at(dx(i),dy(i)))-base;
        float k=a.weight[Layer*taps+i];
        b+=v*k;bb+=v*k*v;ab+=v*a.templateValue[Layer*taps+i];
    }
    float var=bb-b*b*a.inv[Layer];
    return var>1.e-5f?clampf(ab*rsqrtf(var),-1.f,1.f):0.f;
}
GD float4 getCandidate(Ray r,Tiles t,Field in,float4 p,int row,float step,int mode,unsigned seed){
    if(row==0)return p;
    if(row<=4){
        p.x+=((row&1)?-1.f:1.f)*(row<3?1.f:3.5f)*step;
        return p;
    }
    if(mode<2){
        p.x+=(row==5?-9.f:row==6?9.f:0.f)*step;
        if(row==7)p=face(p.x,p.w);
        return p;
    }
    if(row<=6) {
        unsigned mask=in.views[r.id()];
        int slot=t.at(r.ref,r.x,r.y,(row-5)%t.count);
        if(slot==255)slot=0;
        if(mask)slot=atRank(mask,(row-5)%__popc(mask));
        return crossProposal(r,in,p.x,slot);
    }
    Random rng(seed^r.id());
    float best=1.e9f;
    float4 winner=p;
    #pragma unroll
    for(int k=0;k<6;k++){
        int radius=3<<((k>>1)&3);
        int x=clipped(r.x+rng.index(2*radius+1)-radius,r.g.w);
        int y=clipped(r.y+rng.index(2*radius+1)-radius,r.g.h);
        int id=r.g.at(r.ref,x,y);
        float4 q=move(in.plane[id],r.x-x,r.y-y);
        float loss=q.w+.009f*fabsf(r.g.gray(r.ref,x,y)-r.gray())-.2f*int(in.quality[id]>=128);
        if(loss<best && legal(r,q)){best=loss;winner=q;}
    }
    return winner;
}
template<int Warps>
__global__ void reviewRays(Geometry fine,Geometry g,Geometry coarse,Tiles t,
                           Field in,Field out,Settings s){
    __shared__ Patches storage[Warps];
    int i=blockIdx.x*Warps+threadIdx.y;
    if(i>=g.size())return;
    Ray r{g,i%g.w,(i/g.w)%g.h,i/g.n()};
    int lane=threadIdx.x,row=lane&7,col=lane/8;
    auto& patch=storage[threadIdx.y];
    float4 before=in.plane[i];
    auto label=in.quality[i];
    auto mask=in.views[i];
    if((s.support && label==123) || (s.hold && label==124)){
        if(!lane)out.set(i,before,mask,label);
        return;
    }
    prepare<0>(patch,r,fine);prepare<1>(patch,r,g);prepare<2>(patch,r,coarse);
    int anchor=mask?__ffs(mask)-1:t.at(r.ref,r.x,r.y,0);
    float step=.65f*pitch(r,anchor,before.x);
    auto p=getCandidate(r,t,in,before,row,step,s.review,s.seed);
    bool valid=legal(r,p);
    __syncwarp();
    float cost=0,mass=0;
    unsigned views=0;
    float wide=s.reviewWide;
    for(int j=col;j<t.count;j+=4){
        int slot=t.at(r.ref,r.x,r.y,j);
        if(!valid || slot==255)continue;
        const auto& link=r.node().link[slot];
        Warp H(r,p,link);
        if(!H.valid(g))continue;
        float now=correlation<1>(patch,g,H,link.other);
        float detail=correlation<0>(patch,fine,H,link.other);
        float broad=wide>0?correlation<2>(patch,coarse,H,link.other):now;
        float corr=(detail+now*1.35f+wide*broad)/(2.35f+wide);
        float err=geom(r,in,link,H.h);
        float agree=1.f/(1.f+err*err);
        float w=clampf(1.05f+corr,.15f,1.f);
        if(s.review==3)w*=.25f+.75f*agree;
        cost+=w*(1.f-corr+s.geometry*(1.f-agree)*2.f);
        mass+=w;
        if(corr>.40f || (err<.7f && corr>.05f))views|=1u<<slot;
    }
    #pragma unroll
    for(int delta:{16,8}){
        cost+=__shfl_xor_sync(all,cost,delta);
        mass+=__shfl_xor_sync(all,mass,delta);
        views|=__shfl_xor_sync(all,views,delta);
    }
    float score=mass>0?(cost+.65f)/(mass+.65f):20.f;
    float mid=__shfl_sync(all,score,0),l=__shfl_sync(all,score,1),u=__shfl_sync(all,score,2);
    float best=mid;
    int choice=0;
    #pragma unroll
    for(int k=1;k<8;k++){
        float penalty=k<=2?.001f:k<=4?.008f:.018f;
        float val=__shfl_sync(all,score,k)+penalty;
        if(val<best){best=val;choice=k;}
    }
    if(lane==choice){
        if(!(best<8.f)){out.set(i,before,mask,label);return;}
        float curvature=l+u-2*mid;
        if(!choice && mid<l && mid<u && curvature>.025f){
            float4 q=p;
            q.x+=.5f*step*(l-u)/curvature;
            if(legal(r,q))p=q;
        }
        p.w=best;
        out.set(i,p,views?views:mask,label);
    }
}
}
void review(Geometry fine,Geometry here,Geometry coarse,Tiles t,Field in,Field out,Settings s) {
    reviewRays<4><<<up(here.size(),4),dim3(32,4)>>>(fine,here,coarse,t,in,out,s);
    CUDA(cudaGetLastError());
}
}
