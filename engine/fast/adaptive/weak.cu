#include "ncc.cuh"
namespace idpe::adaptive {
constexpr int rays=12;
struct Anchor {
    int x,y;
    float rho,weight;
    GD float residual(float4 p)const{
        return fabsf(rho-(p.x+x*p.y+y*p.z))/rho;
    }
};
GD float det(int x,int y,int u,int v){return float(x*v-y*u);}
GD float4 triplet(const Anchor& a,const Anchor& b,const Anchor& c) {
    int dx=b.x-a.x,dy=b.y-a.y,ex=c.x-a.x,ey=c.y-a.y;
    float area=det(dx,dy,ex,ey);
    float s=det(b.x,b.y,c.x,c.y),t=det(c.x,c.y,a.x,a.y);
    float u=det(a.x,a.y,b.x,b.y);
    // Use the projective area signs to test containment at the same time.
    if(fabsf(area)<4 || s*area<0 || t*area<0 || u*area<0)return face(0);
    float a1=b.rho-a.rho,b1=c.rho-a.rho;
    float ax=(a1*ey-b1*dy)/area,ay=(b1*dx-a1*ex)/area;
    return make_float4(a.rho-ax*a.x-ay*a.y,ax,ay,2);
}
GD float fitScore(float4 p,const Anchor* pts,int n){
    float sum=0;
    #pragma unroll 1
    for(int i=0;i<n;i++){
        float r=pts[i].residual(p);
        sum+=pts[i].weight*fmaxf(0.f,1.f-sqr(100.f*r));
    }
    return sum;
}
GD int trace(Ray r,Field in,float intensity,Anchor* hits,Random& rng){
    float angle=rng.value()*(6.2831853f/rays);
    int n=0;
    #pragma unroll 1
    for(int k=0;k<rays;k++){
        float dx,dy;
        __sincosf(angle+k*(6.2831853f/rays),&dy,&dx);
        float before=intensity,barrier=0;
        int skip=2+rng.index(4);
        #pragma unroll 1
        for(int a=1;a<=80;a+=a<8?1:a<26?2:4) {
            int x=__float2int_rn(dx*a),y=__float2int_rn(dy*a);
            if(!r.g.in(r.x+x,r.y+y))break;
            float l=r.g.gray(r.ref,r.x+x,r.y+y);
            float jump=fabsf(l-before);
            barrier=fmaxf(barrier,jump);
            if(barrier>42.f && a>2)break;
            before=l;
            int id=r.g.at(r.ref,r.x+x,r.y+y);
            if(a<skip || in.quality[id]<128)continue;
            float w=__expf(-.008f*a-.014f*fabsf(l-intensity)-.018f*barrier);
            hits[n++]={x,y,in.plane[id].x,w};
            break;
        }
    }
    return n;
}
// Assign patches after robust fitting, keeping a single remote support set
// for every competing plane. Changing supports per proposal would bias the
// normalized comparison toward the easiest remote observations.
struct Supports {
    Anchor points[rays];
    int n=0;
    unsigned mask=0;
    float4 fit=face(0.f);
    float score=0;
    GD void find(Ray r,Field in,Settings s,Random& rng){
        n=trace(r,in,r.gray(),points,rng);
        if(n<3)return;
        #pragma unroll 1
        for(int a=0;a<s.weakTrials;a++){
            int i=rng.index(n),j=(i+n/3+rng.index(max(1,n/4)))%n;
            int k=(i+(2*n)/3+rng.index(max(1,n/4)))%n;
            float4 model=triplet(points[i],points[j],points[k]);
            if(!legal(r,model))continue;
            float cost=fitScore(model,points,n);
            if(cost>score){fit=model;score=cost;}
        }
        if(score<.8f){fit=face(0.f);return;}
        for(int a=0;a<s.weakPatches;a++){
            int pick=-1;
            float best=.014f;
            for(int i=0;i<n;i++){
                if(mask&(1u<<i))continue;
                float v=points[i].residual(fit)+.002f*(1.f-points[i].weight);
                if(v<best){best=v;pick=i;}
            }
            if(pick<0)break;
            mask|=1u<<pick;
        }
    }
};
GD float remoteEvidence(Ray r,Field in,float4 p,int slot,const Supports& support,
                        const Patch<3>& center,Settings s){
    const auto& link=r.node().link[slot];
    Warp warp(r,p,link);
    if(!warp.valid(r.g))return 2.f;
    float here=center.score(r.g,link.other,warp,3);
    float extra=0;
    int valid=0;
    float value=r.gray();
    for(unsigned m=support.mask;m;m&=m-1){
        const Anchor& a=support.points[__ffs(m)-1];
        Ray b{r.g,r.x+a.x,r.y+a.y,r.ref};
        Warp remote=warp;
        remote.h=warp.at(a.x,a.y);
        if(!remote.valid(r.g))continue;
        Patch<3> sample(b,2,value);
        extra+=sample.score(r.g,link.other,remote,2);
        valid++;
    }
    float central=valid?here*.25f+.75f*extra/valid:here;
    return central+s.geometry*geom(r,in,link,warp.h);
}
__global__ void rescue(Geometry g,Tiles t,Field in,Field out,Settings s,int iter){
    Ray r=threadRay(g);
    if(!g.in(r.x,r.y))return;
    int id=r.id();
    int quality=in.quality[id];
    float4 current=in.plane[id];
    unsigned mask=in.views[id];
    if(quality>=128){out.set(id,current,mask,quality);return;}
    Random rng((id^s.seed)+unsigned(iter)*52021u);
    Supports a;
    a.find(r,in,s,rng);
    if(__popc(a.mask)<3){out.set(id,current,mask,quality);return;}
    Patch<3> center(r,3);
    Best best(current,mask);best.p.w=20;
    // Source weights come from the same eligible tile group. Re-evaluate
    // both the inlier plane and the previous estimate with on-plane warps.
    float baseline=0;
    for(int k=0;k<2;k++) {
        float4 p=k?a.fit:current;
        Summary v;
        for(int j=0;j<t.count;j++){
            int slot=t.at(r.ref,r.x,r.y,j);
            if(slot==255)break;
            v.add(remoteEvidence(r,in,p,slot,a,center,s),slot);
        }
        float score=v.total(min(t.count,r.lens().count),s.visibility);
        if(k==0)baseline=score;
        else score-=s.prior*fminf(1.f,a.score*.25f);
        best.offer(p,score,v.views());
    }
    int q=best.p.w<baseline?min(s.tileMode==3?116:(s.support || s.models?122:127),int(20*a.score)):quality;
    out.set(id,best.p,best.mask,q);
}
void weak(const Geometry& g,Tiles t,Field in,Field out,Settings s,int iter) {
    rescue<<<g.blocks(),dim3(32,4)>>>(g,t,in,out,s,iter);
    CUDA(cudaGetLastError());
}
}
