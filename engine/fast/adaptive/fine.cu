#include "ncc.cuh"
#include "lean.cuh"
#include "partners.cuh"
#include "mixture.cuh"
namespace idpe::adaptive {
struct Option {
    float4 p;
    float cost;
    int id;
};
template<bool Split,int Width> GD float fineCost(Ray r,Field coarse,Geometry parent,float4 p,const Patch<Width>& patch,
                  unsigned views,Settings s,mixture::Alternatives alt) {
    float acc=0;
    int n=0;
    while(views){
        int slot=__ffs(views)-1;views&=views-1;
        auto& link=r.node().link[slot];
        Warp warp(r,p,link);
        float c=patch.score(r.g,link.other,warp,s.fineSpace);
        if(c<2.f && s.geometry>0) {
            // A subpixel point in the full image has a unique corresponding
            // coordinate in the coarser map, including odd image sizes.
            float2 t=pixel(warp.h);
            float a=.5f*t.x-.25f,b=.5f*t.y-.25f;
            int u=clipped(__float2int_rn(a),parent.w),v=clipped(__float2int_rn(b),parent.h);
            int src=parent.at(link.other,u,v);
            float4 source=Split?alt.verifier(coarse,src):coarse.plane[src];
            float4 q=move(source,a-u,b-v);
            c+=s.geometry*fminf(3.f,link.roundtrip(r.x,r.y,warp.h,q.x));
        }
        acc+=c;n++;
    }
    return acc/max(1,n);
}
template<int Width,bool Split=false> __global__ void promote(Geometry g,Geometry parent,Field coarse,Field out,Settings s,
                                                         mixture::Alternatives alt){

    Ray r=threadRay(g);
    if(!g.in(r.x,r.y))return;
    int id=r.id();
    float a=.5f*r.x-.25f,b=.5f*r.y-.25f;
    float center=r.gray();
    Option candidates[4];
    #pragma unroll
    for(int i=0;i<4;i++){
        int u=clipped((r.x>>1)+(i&1)*(2*(r.x&1)-1),parent.w);
        int v=clipped((r.y>>1)+(i>>1)*(2*(r.y&1)-1),parent.h);
        int pos=parent.at(r.ref,u,v);
        float4 source=Split?alt.primary(coarse,pos,r):coarse.plane[pos];
        float4 p=lift(source,a-u,b-v);
        if(!legal(r,p))p=face(source.x);
        float diff=fabsf(center-parent.gray(r.ref,u,v));
        float c=fminf(.5f,.009f*diff)+.15f*p.w+(i?.05f:0.f);
        candidates[i]={p,c,pos};
    }
    #pragma unroll
    for(int i=1;i<4;i++){
        #pragma unroll
        for(int k=i;k>=1;k--){
            if(candidates[k].cost<candidates[k-1].cost){
                auto swap=candidates[k-1];candidates[k-1]=candidates[k];candidates[k]=swap;
            }
        }
    }
    unsigned mask=coarse.views[candidates[0].id];
    if(!mask)mask=(1u<<min(s.fineViews,r.lens().count))-1;
    unsigned use=0;
    for(int j=0;j<s.fineViews && mask;j++){
        use|=mask&(-mask);mask&=mask-1;
    }
    if((s.finish==2 || s.finish==3) && g.step<=s.finishLevel)s.fineSpace=aperture(r,s);
    Patch<Width> patch(r,s.fineSpace);
    int pick=candidates[0].id;
    float best=1e8f;
    float4 cur=candidates[0].p;
    for(int j=0;j<s.children;j++){
        auto q=candidates[j];
        if(j>0 && fabsf(q.p.x-cur.x)<1e-6f*q.p.x && q.p.y==cur.y && q.p.z==cur.z)continue;
        q.p.w=fineCost<Split>(r,coarse,parent,q.p,patch,use,s,alt);
        if constexpr(Split){
            if(alt.plan.rule==mixture::Recheck && coarse.quality[q.id]==124){
                // Cross the two intercepts at a common center, with the same
                // prior, camera links, child footprint and source map.
                int u=q.id%parent.w,v=(q.id%parent.n())/parent.w;
                float4 other=lift(alt.other(coarse,q.id),a-u,b-v);
                if(legal(r,other)){
                    other.w=fineCost<true>(r,coarse,parent,other,patch,use,s,alt);
                    if(other.w<q.p.w)q.p=other;
                }
            }
        }
        float cost=q.p.w+s.prior*q.cost;
        if(cost<best){best=cost;cur=q.p;pick=q.id;}
    }
    if((s.tileMode==3 && coarse.quality[pick]==118) || (s.hold && coarse.quality[pick]==124) || (s.support && coarse.quality[pick]==123)){
        out.set(id,cur,coarse.views[pick],coarse.quality[pick]);
        return;
    }
    float step=.75f*pitch(r,__ffs(use)-1,cur.x);
    if(s.partners==3 && g.step<=s.finishLevel){
        float sum=0;
        for(unsigned choices=use;choices;choices&=choices-1)
            sum+=r.disp(__ffs(choices)-1,cur.x);
        step=.75f*fminf(.05f*cur.x,__popc(use)/fmaxf(sum,1.f));
    }
    for(int iteration=0;iteration<s.fineSearch;iteration++){
        float4 left=cur,right=cur;
        left.x-=step;right.x+=step;
        bool l=legal(r,left),u=legal(r,right);
        left.w=l?fineCost<Split>(r,coarse,parent,left,patch,use,s,alt):FLT_MAX;
        right.w=u?fineCost<Split>(r,coarse,parent,right,patch,use,s,alt):FLT_MAX;
        if(l && u && cur.w<left.w && cur.w<right.w){
            float slope=left.w+right.w-2.f*cur.w;
            if(slope>.03f){
                float dx=.5f*(left.w-right.w)/slope;
                auto center=cur;
                center.x+=clampf(dx,-.5f,.5f)*step;
                // The quadratic predicts a position, not its NCC. Keep
                // the chart and its measured objective together.
                if(legal(r,center)){
                    center.w=fineCost<Split>(r,coarse,parent,center,patch,use,s,alt);
                    if(center.w<cur.w)cur=center;
                }
            }
        }else if(fminf(left.w,right.w)+.02f<cur.w){
            cur=left.w<right.w?left:right;
        }
        step*=.5f;
    }
    out.set(id,cur,coarse.views[pick],coarse.quality[pick]);
}
void mixture::promoteHalf(Geometry g,Geometry parent,Field coarse,Field out,Settings s,Alternatives alt){
    promote<3,true><<<g.blocks(),dim3(32,4)>>>(g,parent,coarse,out,s,alt);
    CUDA(cudaGetLastError());
}
void subdivide(const Geometry& g,const Geometry& parent,Field coarse,Field out,Settings s) {
    dim3 block(32,4);
    if(g.step<=s.finishLevel && s.partners){
        partners<<<parent.blocks(),block>>>(parent,coarse,s);
        CUDA(cudaGetLastError());
    }
    if(g.step<=s.lean)return fastLift(g,parent,coarse,out,s);
    int mode=g.step<=s.finishLevel?s.finish:0;
    if(mode==4)promote<6><<<g.blocks(),block>>>(g,parent,coarse,out,s,mixture::Alternatives{});
    else if(mode==3 || mode==1)promote<5><<<g.blocks(),block>>>(g,parent,coarse,out,s,mixture::Alternatives{});
    else promote<3><<<g.blocks(),block>>>(g,parent,coarse,out,s,mixture::Alternatives{});
    CUDA(cudaGetLastError());
}
__global__ void convert(Geometry g,Field field,Maps out,int ref,Lens native,float unit){
    int x=blockIdx.x*blockDim.x+threadIdx.x,y=blockIdx.y*blockDim.y+threadIdx.y;
    if(!g.in(x,y))return;
    int i=g.at(ref,x,y);
    auto p=field.plane[i];
    int k=y*g.w+x;
    // Native camera normals depend only on the direction of the local
    // inverse-depth plane. Undo the scale once per depth before fusion.
    auto world=native.toWorld(x,y,p);
    world.w*=unit;
    out.plane[k]=world;
    out.state[k]=field.quality[i]>=128?STRONG:WEAK;
}
void finalCloud(const std::vector<View>& scene,const Geometry& g,FieldData& data,pictures::Pictures& images,
                const std::string& path,Settings s,Runtime& time,cloud::Preparation& output) {
    if(!s.ordered){
        for(const auto& v:scene)if(!v.block.empty())throw std::runtime_error("block masks require ordered fusion");
        return parallelCloud(g,data,images,path,s,time);
    }
    std::vector<MapOwner> maps(g.m);
    data.mask.reset();
    for(int ref=0;ref<g.m;ref++) {
        maps[ref].plane.reset(g.n());
        maps[ref].state.reset(g.n());
        convert<<<dim3(up(g.w,32),up(g.h,4)),dim3(32,4)>>>(g,data.get(),maps[ref].get(),ref,makeLens(scene[ref],1),s.unit);
    }
    data=FieldData();
    time.mark("world");
    Config cfg;cfg.rule=s.rule;
    cfg.sight=s.sight;cfg.sightGrid=s.sightGrid;
    cfg.writer=s.writer;cfg.decoded=&images;cfg.pruneFusion=true;cfg.boundFusion=s.boundFusion;cfg.profile=s.profile;cfg.threads=s.threads;
    fuse(scene,maps,path,cfg,&output);
    time.mark("fusion");
}
}
