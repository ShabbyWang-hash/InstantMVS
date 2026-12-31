#include "orientation.cuh"
#include "differential.cuh"
namespace idpe::adaptive {
namespace alignment {
GD float linearize(const Ray& r,const Link& link,const Warp& warp,float step,int spacing,Linear& data) {
    if(!warp.valid(r.g))return -2;
    float a=r.gray(),b=r.g.grayAt(link.other,warp.h);
    // Sample the actual epipolar line on both sides of the predicted
    // depth. The two projections include the projective denominator.
    auto offset=scale3(link.shift,.5f*step);
    Correlation terms;
    #pragma unroll 1
    for(int j=-5;j<=5;j+=2){
        #pragma unroll
        for(int i=-5;i<=5;i+=2){
            int u=i*spacing,v=j*spacing;
            float x=r.g.gray(r.ref,r.x+u,r.y+v)-a;
            auto h=warp.at(u,v);
            if(!(h.z>fabsf(offset.z)))continue;
            float y=r.g.grayAt(link.other,h)-b;
            float high=r.g.grayAt(link.other,madd(offset,1.f,h));
            float low=r.g.grayAt(link.other,madd(offset,-1.f,h));
            float d=high-low;
            float mass=__expf(-.02f*sqrtf(float(i*i+j*j))-fabsf(x)*(1.f/18.f));
            terms.add(x,y,vec(d,i*.2f*d,j*.2f*d),mass);
        }
    }
    return terms.finish(data);
}
GD void optimize(const Ray& r,Tiles t,Field in,Settings s,float4& p,unsigned& mask) {
    unsigned sources=0;
    float scale=0;
    int count=0;
    for(int j=0;j<t.count && count<s.polishViews;j++){
        int slot=t.at(r.ref,r.x,r.y,j);
        if(slot==255)break;
        if(mask && !(mask&(1u<<slot)))continue;
        auto& link=r.node().link[slot];
        auto h=link.project(r.x,r.y,p.x);
        if(!r.g.contains(h))continue;
        sources|=1u<<slot;
        scale=fmaxf(scale,link.sensitivity(h));
        count++;
    }
    if(!(scale*p.x>5))return;
    float step=fminf(.015f*p.x,1.f/scale);
    Linear total;
    float support=0;
    unsigned peers=0;
    for(unsigned q=sources;q;q&=q-1){
        int slot=__ffs(q)-1;
        const auto& link=r.node().link[slot];
        Warp warp(r,p,link);
        Linear piece;
        float corr=linearize(r,link,warp,step,s.polishSpace,piece);
        if(!(corr>.3f))continue;
        float weight=sqr(clampf((corr-.30f)/.6f,.0f,1.f));
        if(s.polish>=2) {
            auto other=crossProposal(r,in,p.x,slot);
            if(legal(r,other)){
                float e=(other.x-p.x)/step;
                float agreement=1.f/(1.f+e*e);
                weight*=.35f+.65f*agreement;
                float k=s.polishPrior*agreement*(.03f+.20f*piece.H.trace());
                int radius=5*s.polishSpace;
                piece.observation(vec(1,0,0),e,k);
                float dy=radius*(other.y-p.y)/step,dz=radius*(other.z-p.z)/step;
                float reg=.14f*k/(1.f+dy*dy+dz*dz);
                piece.observation(vec(0,1,0),dy,reg);
                piece.observation(vec(0,0,1),dz,reg);
            }
        }
        support+=weight;
        total.merge(piece,weight);
        if(corr>.55f)peers|=1u<<slot;
    }
    if(!(support>.11f))return;
    float3 delta;
    if(!total.H.solve(total.g,delta,.0015f*support+.01f*total.H.trace()))return;
    float distance=fabsf(delta.x)+fabsf(delta.y)+fabsf(delta.z);
    float inv=step*.83f/fmaxf(1.f,distance);
    float4 b=p;
    b.x+=inv*delta.x;
    b.y+=inv*delta.y/(5*s.polishSpace);
    b.z+=inv*delta.z/(5*s.polishSpace);
    if(!legal(r,b))return;
    p=b;
    if(peers && !mask)mask=peers;
}
__global__ void solveStep(Geometry g,Tiles t,Field in,Field out,Settings s) {
    auto r=threadRay(g);
    if(!g.in(r.x,r.y))return;
    auto i=r.id();
    float4 p=in.plane[i];
    unsigned mask=in.views[i];
    int label=in.quality[i];
    if(!(s.support && label==123) && !(s.hold && label==124))
        optimize(r,t,in,s,p,mask);
    out.set(i,p,mask,label);
}
}
void polish(Geometry g,Tiles t,Field in,Field out,Settings s){
    alignment::solveStep<<<g.blocks(),dim3(32,4)>>>(g,t,in,out,s);
    CUDA(cudaGetLastError());
}
}
