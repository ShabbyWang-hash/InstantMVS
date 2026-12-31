// Compact local disparity profiles with optional path regularization in
// physical inverse depth. Keep the original field immutable for every cost.
#include "ncc.cuh"
#include "curve_path.cuh"
namespace idpe::adaptive {
namespace curve {
__global__ void choose(Geometry g,Tiles t,Field in,Settings s,Chart* model,unsigned* partners){
    auto r=threadRay(g);
    if(!g.in(r.x,r.y))return;
    int i=r.id();
    auto p=in.plane[i];
    Patch<3> patch(r,2);
    float cost[4]={4,4,4,4};
    int link[4]={-1,-1,-1,-1};
    int first=t.at(r.ref,r.x,r.y,0);
    for(int j=0;j<t.count;j++){
        int slot=t.at(r.ref,r.x,r.y,j);
        if(slot==255)break;
        auto& b=r.node().link[slot];
        Warp warp(r,p,b);
        if(!warp.valid(g))continue;
        float old=(in.views[i]>>slot)&1;
        float value=patch.score(g,b.other,warp,2);
        float turn=geom(r,in,b,warp.h);
        float total=fminf(1.f,value)+.19f*turn-.10f*old+.006f*slot;
        #pragma unroll
        for(int k=0;k<4;k++){
            if(total<cost[k]){
                float a=cost[k];cost[k]=total;total=a;
                int v=link[k];link[k]=slot;slot=v;
            }
        }
    }
    unsigned selected=0;
    if(link[0]<0)link[0]=first;
    float sum=0,peak=0;
    #pragma unroll
    for(int j=0;j<4;j++){
        int slot=link[j];
        if(slot<0 || j>=s.curveViews || (j && cost[j]>fmaxf(cost[0]+.75f,1.25f)))continue;
        float d=r.disp(slot,p.x);
        if(!isfinite(d) || !(d>0))continue;
        selected|=1u<<slot;
        sum+=d;peak=fmaxf(peak,d);
    }
    if(!selected)selected=1u<<first;
    float density=.65f*sum/__popc(selected)+.35f*peak;
    float step=clampf(s.curvePitch/fmaxf(1.f,density),p.x*1.e-6f,p.x*.025f);
    float cap=step*2;
    model[i]={p.x,step,clampf(p.y,-cap,cap),clampf(p.z,-cap,cap)};
    partners[i]=selected;
}
template<int Width>
__global__ void sample(Geometry g,const Chart* chart,const unsigned* partners,Field in,
                        Settings s,uchar* volume){
    int lane=threadIdx.x%extent;
    int i=(blockIdx.x*blockDim.y+threadIdx.y)*2+threadIdx.x/extent;
    if(i>=g.size())return;
    Ray r{g,i%g.w,(i/g.w)%g.h,i/g.n()};
    auto p=in.plane[i];
    p.x=chart[i].depth(lane);
    auto k=size_t(i)*extent+lane;
    if(!legal(r,p)){
        volume[k]=255;return;
    }
    Patch<Width> patch(r);
    Summary score;
    unsigned choice=partners[i];
    for(unsigned m=choice;m;m&=m-1){
        int slot=__ffs(m)-1;
        auto& link=r.node().link[slot];
        Warp H(r,p,link);
        float v=patch.score(g,link.other,H);
        if(v<2 && s.curveGeo>0){
            float reproj=geom(r,in,link,H.h);
            v+=s.curveGeo*fminf(2.f,reproj);
        }
        score.add(fminf(v,2.f),slot);
    }
    float photo=score.total(__popc(choice),s.visibility);
    float cost=fmaxf(0,photo)+s.curvePrior*abs(lane-zero);
    // A reserved saturation code distinguishes invalid depth labels.
    volume[k]=uchar(__float2int_rn(fminf(254.f,136.f*cost)));
}
__global__ void pick(Geometry g,const Chart* chart,const unsigned* partners,Field in,Field out,Settings s,
                     const uchar* local,const unsigned short* paths){
    int lane=threadIdx.x%extent;
    int i=(blockIdx.x*blockDim.y+threadIdx.y)*2+threadIdx.x/extent;
    if(i>=g.size())return;
    unsigned mask=0xffffu<<((threadIdx.x/extent)*extent);
    size_t idx=size_t(i)*extent+lane;
    int data=local[idx];
    int cost=data==255?16383:paths?paths[idx]:data*4;
    // Tie order: nearest to the incoming hypothesis, then lower inverse depth.
    int key=cost*256+abs(lane-zero)*extent+lane;
    int best=shiftMin(mask,key);
    int k=best%extent;
    int a=costAt(mask,cost,k-1,16383);
    int b=costAt(mask,cost,k,16383);
    int c=costAt(mask,cost,k+1,16383);
    int raw=costAt(mask,data,k,255);
    int rival=shiftMin(mask,abs(lane-k)>2?cost:16383);
    int center=costAt(mask,cost,zero,16383);
    if(lane)return;
    Ray r{g,i%g.w,(i/g.w)%g.h,i/g.n()};
    float4 p=in.plane[i];
    int q=in.quality[i];unsigned use=in.views[i];
    if(raw<180 && (k==zero || center-b>=3)){
        float dx=0;
        if(a<16383 && c<16383 && a+c-2*b>3)
            dx=clampf(.5f*(a-c)/(a+c-2*b),-.5f,.5f);
        float4 next=p;
        next.x=chart[i].depth(k)+dx*chart[i].step;
        next.w=raw*(1.f/136.f);
        if(legal(r,next)){
            p=next;
            use=partners[i];
            if(rival<16383 && rival-b>36 && raw<64 && k>0 && k<extent-1)
                q=max(q,128+min(127,(rival-b)/3));
            else if(abs(k-zero)>2 && q>=128)q=0;
        }
    }
    out.set(i,p,use,q);
}
}
void refineCurve(Geometry g,Tiles t,Field in,Field out,Settings s,Runtime& time){
    using namespace curve;
    size_t size=size_t(g.size())*extent;
    Buffer<Chart> model(g.size());
    Buffer<unsigned> slots(g.size());
    Buffer<uchar> costs(size);
    Buffer<unsigned short> sums(s.curveMode==1?0:size);
    choose<<<g.blocks(),dim3(32,4)>>>(g,t,in,s,model.get(),slots.get());
    time.mark("chart",g.step);
    dim3 threads(32,4);
    int groups=up(g.size(),8);
    if(s.curvePatch==6)sample<6><<<groups,threads>>>(g,model.get(),slots.get(),in,s,costs.get());
    else if(s.curvePatch==5)sample<5><<<groups,threads>>>(g,model.get(),slots.get(),in,s,costs.get());
    else sample<3><<<groups,threads>>>(g,model.get(),slots.get(),in,s,costs.get());
    time.mark("curve",g.step);
    if(sums.size()){
        sums.fill();
        aggregate(g,model.get(),costs.get(),sums.get(),s.curvePower,s.curveMode>=3);
        time.mark("path",g.step);
    }
    pick<<<groups,threads>>>(g,model.get(),slots.get(),in,out,s,costs.get(),sums.get());
    time.mark("recenter",g.step);
}
}
