// A cooperative weak-pixel pass at the actual pyramid scale. One warp owns
// a query from ray tracing through consensus and multiview refinement.
// No precomputed point lists, cost volumes or global per-ray buffers.
#include "orientation.cuh"
#include "triangle.h"
#ifdef IDPE_ANCHOR_OBSERVER
#include <fstream>
#include <iomanip>
#endif
namespace idpe::adaptive {
#ifdef IDPE_ANCHOR_OBSERVER
namespace recorded {
#include "observe.inc"
#else
namespace anchors {
#endif
constexpr unsigned full=0xffffffffu;
struct Hit {int x,y;float rho,w;};
struct Panel {
    Patch<6,true> here;
    int spacing;
    float3 norm[32];
    Patch<3> other[8];
    Hit hits[32];
    int order[8],slots[8];
};
GD float4 broadcast(float4 q,int j){
    return make_float4(__shfl_sync(full,q.x,j),__shfl_sync(full,q.y,j),
                       __shfl_sync(full,q.z,j),__shfl_sync(full,q.w,j));
}
GD float maximum(float v){
    #pragma unroll
    for(int j=16;j;j/=2)v=fmaxf(v,__shfl_xor_sync(full,v,j));
    return v;
}
GD int bestIndex(float v){
    float z=maximum(v);
    return __ffs(__ballot_sync(full,z==v))-1;
}
GD Hit seek(Ray r,Field in,int lane,float value,float phase,Random& rng){
    float dx,dy;
    __sincosf((lane+phase)*.19634954085f,&dy,&dx);
    int skip=2+rng.index(5);
    float prev=value,barrier=0;
    #pragma unroll 1
    for(int k=1;k<161;k+=k<20?1:k<54?2:4){
        int u=__float2int_rn(k*dx),v=__float2int_rn(k*dy);
        int x=r.x+u,y=r.y+v;
        if(!r.g.in(x,y))break;
        float f=r.g.gray(r.ref,x,y);
        barrier=fmaxf(barrier,fabsf(prev-f));prev=f;
        if(barrier>40 && k>2)break;
        int j=r.g.at(r.ref,x,y);
        if(k<skip || in.quality[j]<128)continue;
        float w=__expf(-.006f*k-.014f*fabsf(value-f)-.014f*barrier);
        return {u,v,in.plane[j].x,w};
    }
    return {};
}
GD float4 fit(Hit a,Hit b,Hit c){
    int ab=a.x*b.y-b.x*a.y,bc=b.x*c.y-c.x*b.y,ca=c.x*a.y-a.x*c.y;
    int area=ab+bc+ca;
    if(abs(area)<5 || ab*area<0 || bc*area<0 || ca*area<0)return {};
    float u=b.rho-a.rho,v=c.rho-a.rho;
    float dy=((b.x-a.x)*v-(c.x-a.x)*u)/area;
    float dx=(u*(c.y-a.y)-v*(b.y-a.y))/area;
    return make_float4(a.rho-dx*a.x-dy*a.y,dx,dy,2.f);
}
GD float error(Hit h,float4 p) {
    return fabsf(p.x+p.y*h.x+p.z*h.y-h.rho)/h.rho;
}
#include "triangle.cuh"
GD int selectSupports(Ray r,Panel& a,Field in,int lane,Settings s,Random& rng,float4& best){
    float phase=__shfl_sync(full,rng.value(),0);
    float center=r.gray();
    auto hit=seek(r,in,lane,center,phase,rng);
    a.hits[lane]=hit;
    if(s.anchorFit==2)a.norm[lane]=hitNormal(r,in,hit);
    unsigned wanted=__ballot_sync(full,hit.w>0);
    int size=__popc(wanted);
    __syncwarp();
    if(size<3)return 0;
    float peak=0;unsigned key=0;int trial=0x7fffffff;
    float tol=s.anchorTol;
    if(s.anchorFit)peak=propose(r,a,lane,s,rng,wanted,size,best,key,trial);
    else
    for(int t=lane;t<s.weakTrials;t+=32){
        int i=rng.index(size);
        int j=(i+size/3+rng.index(max(1,size/4)))%size;
        int k=(i+2*size/3+rng.index(max(1,size/4)))%size;
        auto p=fit(a.hits[atRank(wanted,i)],a.hits[atRank(wanted,j)],a.hits[atRank(wanted,k)]);
        if(!legal(r,p))continue;
        float value=0;
        #pragma unroll 4
        for(int z=0;z<32;z++){
            auto b=a.hits[z];
            if(b.w>0)value+=b.w*fmaxf(0.f,1.f-sqr(error(b,p)/tol));
        }
        if(value>peak){peak=value;best=p;key=encode(atRank(wanted,i),atRank(wanted,j),atRank(wanted,k));}
    }
    int leader;
    if(s.anchorFit){
        float maxv=maximum(peak);
        if(maxv<=-1.e18f)return 0;
        leader=__reduce_min_sync(full,peak==maxv?trial:0x7fffffff)&31;
    }else leader=bestIndex(peak);
    best=broadcast(best,leader);
    key=__shfl_sync(full,key,leader);
    peak=__shfl_sync(full,peak,leader);
    if(!s.anchorFit&&peak<1.2f)return 0;
    float loss=hit.w>0?error(hit,best)+.18f*tol*(1-hit.w):20.f;
    int n=0;
    #pragma unroll
    for(int i=0;i<8;i++){
        float score=maximum(-loss);
        if(score<-tol*1.5f || i>=s.weakPatches)break;
        int at=__ffs(__ballot_sync(full,score==-loss))-1;
        if(lane==at){a.order[i]=lane;loss=20;}
        n++;
    }
    __syncwarp();
    if(n<3)return 0;
    int stride=extent(r,a,s.anchorFoot,lane,key);
    if(lane==0){
        a.spacing=stride;
        if(stride)a.here=Patch<6,true>(r,stride);
    }
    if(lane<n){
        auto q=a.hits[a.order[lane]];
        Ray next{r.g,r.x+q.x,r.y+q.y,r.ref};
        a.other[lane]=Patch<3>(next,s.anchorSpace,center);
    }
    __syncwarp();
    return n;
}
GD float rate(Ray r,Field in,const Panel& a,int n,Settings s,int slot,float4 p,bool geometry) {
    if(!legal(r,p))return 2.f;
    auto& link=r.node().link[slot];
    Warp H(r,p,link);
    if(!H.valid(r.g))return 2.f;
    float score=0;
    int observations=0;
    #pragma unroll 1
    for(int k=0;k<n;k++){
        auto b=a.hits[a.order[k]];
        Warp G=H;G.h=H.at(b.x,b.y);
        if(!G.valid(r.g)){
            int i=r.g.at(r.ref,r.x+b.x,r.y+b.y);
            if(!(in.views[i]&(1u<<slot)))continue;
            score+=2;
        }else score+=a.other[k].score(r.g,link.other,G,s.anchorSpace);
        observations++;
    }
    float loss=a.spacing?a.here.score(r.g,link.other,H,a.spacing):2.f;
    if(observations)loss=.25f*loss+.75f*fminf(2.f,score/observations);
    if(geometry && s.geometry>0)loss+=s.geometry*geom(r,in,link,H.h);
    return loss;
}
GD float sum4(float v){
    v+=__shfl_xor_sync(full,v,8);
    return v+__shfl_xor_sync(full,v,16);
}
GD float sum8(float v){
    v+=__shfl_xor_sync(full,v,1);
    v+=__shfl_xor_sync(full,v,2);
    return v+__shfl_xor_sync(full,v,4);
}
GD float prior(float cost,int lane,float mask,float cut){
    float good=sum8(float(cost<cut)),bad=sum8(float(cost>1.2f));
    float prob=sum8(cost<cut?__expf(-sqr(cost)/.18f):0);
    return bad>=3.f?0:mask*(good>=3.f?prob/good:__expf(-sqr(cut)/.32f));
}
// Preserve all eight draws in the camera likelihood. Only distinct
// proposal rows are physically evaluated. Current, fitted and optional
// perturbations can be scored before the distribution is normalized.
template<bool Compact>
__global__ void update(Geometry g,Tiles t,Field in,Field out,Settings s,int iter
#ifdef IDPE_ANCHOR_OBSERVER
    , Record* trace
#endif
    ) {
    __shared__ Panel all[4];
    __shared__ float cache[4][Compact?128:1];
    float* table=cache[threadIdx.y];
    auto& a=all[threadIdx.y];
    int id=blockIdx.x*4+threadIdx.y,lane=threadIdx.x;
    if(id>=g.size())return;
    auto cur=in.plane[id];unsigned mask=in.views[id];
    auto label=in.quality[id];
#ifdef IDPE_ANCHOR_OBSERVER
    auto& record=trace[id];
    if(!lane){
        record.original=cur;record.committed=out.plane[id];
        record.initialMask=mask;record.finalMask=out.views[id];
        record.before=label;record.after=out.quality[id];
        record.choice=8;
        record.status=label>=128?0:1;
    }
#else
    if(!lane)out.set(id,cur,mask,label);
#endif
    if(label>=128)return;
    Ray r{g,id%g.w,id/g.w%g.h,id/g.n()};
    unsigned seed=(id^s.seed)+unsigned(iter)*52021u;
    Random rng(seed+lane*83177u);
    float4 plane{};
    int n=selectSupports(r,a,in,lane,s,rng,plane);
    if(!n)return;
    int views=min(t.count,r.lens().count);
    int row=lane&7,col=lane>>3;
    if(lane<views)a.slots[lane]=t.at(r.ref,r.x,r.y,lane);
    __syncwarp();
    auto h=a.hits[a.order[row%n]];
    int near=g.at(r.ref,r.x+h.x,r.y+h.y);
    auto proposed=move(in.plane[near],-h.x,-h.y);
    unsigned local=in.views[near];
    const auto& l=r.lens();
    // Current, fitted, five DPE-like random refinements and a transferred
    // plane. Use one source distribution for every hypothesis at this ray.
    Random refine(seed^9928751u);
    float rho=l.lo+(l.hi-l.lo)*refine.value();
    auto tilted=samplePlane(r,cur.x,refine,s);
    auto perturbation=spin(r,cur,refine,.064f);
    auto nearDepth=cur;
    nearDepth.x*=1.f+.02f*refine.signedValue();
    float4 test=cur;
    if(row==1)test=plane;
    if(row==2){test.y*=rho/cur.x;test.z*=rho/cur.x;test.x=rho;}
    if(row==3)test=tilted;
    if(row==4){test=tilted;test.y*=rho/cur.x;test.z*=rho/cur.x;test.x=rho;}
    if(row==5)test=perturbation;
    if(row==6)test=nearDepth;
    if(row==7)test=crossProposal(r,in,cur.x,a.slots[0]);
#ifdef IDPE_ANCHOR_OBSERVER
    unsigned legalRows=__ballot_sync(full,lane<8?row<n&&legal(r,proposed):
                            (lane<16&&(s.anchor>=3||row<2)&&legal(r,test)));
    if(lane<16){
        float4 item=lane<8?proposed:test;
        item.w=100.f;
        record.candidate[lane]=item;
    }
    if(!lane){
        record.status=2;record.supports=n;record.spacing=a.spacing;record.eligible=legalRows;
    }
#endif
    int width=n+(s.anchor>=3?8:2);
    if constexpr(Compact){
        // The first 8 lanes provide the n angular proposals. The next
        // 8 provide the refinements. Source columns are contiguous runs.
        float4 source=lane<8?proposed:test;
        for(int off=0;off<views*width;off+=32){
            int cell=off+lane;
            int slot=cell/width,which=cell%width;
            float4 q=broadcast(source,which<n?which:8+which-n);
            if(slot<views)
                table[cell]=rate(r,in,a,n,s,a.slots[slot],q,which>=n);
        }
        __syncwarp();
    }
    float cut=.8f*__expf(-sqr(float(iter))*(1.f/90.f));
    float prob[2]={},cost[2]={};
    #pragma unroll 1
    for(int j=0;j<2;j++){
        int index=4*j+col;
        int slot=index<views?a.slots[index]:0;
        float c=2.f;
        if(index<views){
            if constexpr(Compact)c=table[index*width+row%n];
            else c=rate(r,in,a,n,s,slot,proposed,false);
        }
        cost[j]=c;
        float factor=sum8((local&(1u<<slot))?.9f:.1f);
        prob[j]=prior(c,lane,factor,cut);
    }
    float total=sum4(prob[0]+prob[1]);
    if(!(total>0))return;
    if(s.anchor>=2){
        float a0=prob[0]/total,a1=prob[1]/total;
        float left=0;
        #pragma unroll
        for(int j=0;j<4;j++){
            float v=__shfl_sync(full,a0,j*8);
            if(j<col)left+=v;
        }
        float right=sum4(a0);
        #pragma unroll
        for(int j=0;j<4;j++){
            float v=__shfl_sync(full,a1,j*8);
            if(j<col)right+=v;
        }
        prob[0]=prob[1]=0;
        Random draw(seed^14736653u);
        #pragma unroll
        for(int k=0;k<15;k++){
            float f=draw.value();
            prob[0]+=(f>=left && f<left+a0);
            prob[1]+=(f>=right && f<right+a1);
        }
#ifdef IDPE_ANCHOR_OBSERVER
        if(!lane)record.status=3;
#endif
        total=sum4(prob[0]+prob[1]);
        if(!(total>0))return;
    }
    float weighted=0;
    unsigned active=0;
    #pragma unroll
    for(int j=0;j<2;j++){
        int i=col+4*j;
        if(i>=views || !(prob[j]>0))continue;
        int slot=a.slots[i];
        auto& neighbor=r.node().link[slot];
        auto pos=neighbor.project(r.x,r.y,proposed.x);
        float c=cost[j];
        if(s.geometry>0)c+=s.geometry*geom(r,in,neighbor,pos);
        weighted+=prob[j]*c;
        active|=1u<<slot;
    }
    active|=__shfl_xor_sync(full,active,8);
    active|=__shfl_xor_sync(full,active,16);
    float score=sum4(weighted)/total;
    int leader=bestIndex(legal(r,proposed)?-score:-100.f);
    float4 best=broadcast(proposed,leader);
    float low=__shfl_sync(full,score,leader);
    if(!legal(r,best))low=100.f;
    bool valid=(s.anchor>=3 || row<2) && legal(r,test);
    float z=0;
    #pragma unroll 1
    for(int j=0;j<2;j++){
        int idx=col+j*4;
        if(valid && idx<views && prob[j]>0){
            if constexpr(Compact)z+=prob[j]*table[idx*width+n+row];
            else z+=prob[j]*rate(r,in,a,n,s,a.slots[idx],test,true);
        }
    }
    float val=sum4(z)/total;
    if(!valid)val=100.f;
    if(row==1)val-=s.anchorBias;
    float baseline=__shfl_sync(full,val,0);
    int which=bestIndex(-val);
    float q=__shfl_sync(full,val,which);
    float4 b=broadcast(test,which);
#ifdef IDPE_ANCHOR_OBSERVER
    if(lane<16)record.candidate[lane].w=lane<8?(legal(r,proposed)?score:100.f):val;
    int selected=q<low?8+(which&7):leader&7;
    if(!lane){record.status=4;record.selected=active;}
#endif
    if(q<low){low=q;best=b;}
    if(!lane && low<baseline && legal(r,best)){
        best.w=fmaxf(0,low);
#ifdef IDPE_ANCHOR_OBSERVER
        record.status=5;record.choice=selected;
#else
        out.set(id,best,active,min(116,12*n));
#endif
    }
}
}
#ifdef IDPE_ANCHOR_OBSERVER
#include "observe_host.inc"
#else
void anchorSearch(Geometry g,Tiles t,Field in,Field out,Settings s,int iter) {
    if(s.anchorPack)anchors::update<true><<<up(g.size(),4),dim3(32,4)>>>(g,t,in,out,s,iter);
    else anchors::update<false><<<up(g.size(),4),dim3(32,4)>>>(g,t,in,out,s,iter);
    CUDA(cudaGetLastError());
}
#endif
}
