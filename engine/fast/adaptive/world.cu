#include "tangent.cuh"
#include "axial.h"
#include "parallel_mode.cuh"
#include <fstream>
namespace idpe::adaptive {
namespace {
__global__ void measure(Geometry g,Field f,Tiles t,Settings s,Measure* samples) {
    Ray r=threadRay(g);
    if(!g.in(r.x,r.y))return;
    samples[r.id()]=check(r,f,t,s);
}
GD Ray unpack(Geometry g,int i){
    int a=i/g.w;
    return {g,i%g.w,a%g.h,a/g.h};
}
GD Hit readHit(Ray r,const Measure& d) {
    const auto& l=r.lens();
    auto p=l.point(r.x,r.y,d.rho);
    float w=clampf(d.strength,.05f,2.f);
    return {coeff(p,d.rho),coeff(unit(minus3(l.center,p)),w)};
}
// Select ties independently of scene naming, vertical direction or semantic
// labels. Pull every tie back onto its original calibrated ray.
__global__ void drawTies(Geometry g,const Measure* measurements,Settings s,Hit* hits,int* ids) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=s.poolSize)return;
    Random rnd(i+s.seed);
    float best=0;
    int pick=-1;
    for(int j=0;j<32;j++){
        int k=rnd.index(g.size());
        auto m=measurements[k];
        if(!m.mask)continue;
        float w=m.strength*(.8f+.5f*rnd.value());
        if(w>best){pick=k;best=w;}
        if(best>.65f)break;
    }
    Hit h{};
    if(pick>=0)h=readHit(unpack(g,pick),measurements[pick]);
    hits[i]=h;ids[i]=pick;
}
GD int unused(const Hit* pool,int n,Random& r){
    for(int j=0;j<12;j++){
        int k=r.index(n);
        if(pool[k].viewing.w>0)return k;
    }
    return -1;
}
GD Hit neighbor(const Measure* all,Ray c,Random& r,int radius){
    for(int j=0;j<16;j++){
        int x=c.x+int(r.signedValue()*radius),y=c.y+int(r.signedValue()*radius);
        if(!c.g.in(x,y))continue;
        Ray a{c.g,x,y,c.ref};
        auto h=all[a.id()];
        if(h.mask && h.strength>.35f)return readHit(a,h);
    }
    return {};
}
GD Surface triangle(Hit a,Hit b,Hit c){
    Surface out{};
    if(!(a.viewing.w>0 && b.viewing.w>0 && c.viewing.w>0))return out;
    float3 p=normal(a.position);
    auto u=minus3(normal(b.position),p),v=minus3(normal(c.position),p);
    auto n=cross3(u,v);
    if(dot3(n,n)<.006f*dot3(u,u)*dot3(v,v)+1e-10f)return out;
    n=unit(n);
    if(dot3(n,normal(a.viewing))<0)n=scale3(n,-1);
    out.form=coeff(n,dot3(p,n));
    out.center=coeff(p,1);
    return out;
}
GD float warpSum(float x){
    #pragma unroll
    for(int j=16;j>0;j/=2)x+=__shfl_down_sync(0xffffffffu,x,j);
    return x;
}
template<int Threads> GD float sum(float v){
    __shared__ float s[Threads/32];
    float x=warpSum(v);
    if(!(threadIdx.x&31))s[threadIdx.x/32]=x;
    __syncthreads();
    x=threadIdx.x<(Threads/32)?s[threadIdx.x]:0;
    if(threadIdx.x<32)x=warpSum(x);
    __syncthreads();
    return x;
}
__global__ void hypotheses(Geometry g,const Measure* measurements,const Hit* hits,const int* ids,
                           Surface* trial,Settings s,int iter){
    constexpr int N=128;
    const int t=blockIdx.x;
    __shared__ Surface candidate;
    if(threadIdx.x==0){
        Random rng(s.seed+iter*830551u+t);
        int i=unused(hits,s.poolSize,rng);
        int j=unused(hits,s.poolSize,rng),k=unused(hits,s.poolSize,rng);
        Surface model{};
        if(i>=0 && j>=0 && k>=0){
            Hit a=hits[i],b=hits[j],c=hits[k];
            // Local triplets can propose smaller surfaces. Scoring is global.
            if(t&3){
                int window=max(12,g.w>>(2+int(t%4)));
                auto ray=unpack(g,ids[i]);
                b=neighbor(measurements,ray,rng,window);
                c=neighbor(measurements,ray,rng,window);
            }
            model=triangle(a,b,c);
            // A measured normal and one tie provide an alternative seed.
            // The inlier search and joint geometric refit are unchanged.
            if(s.normalModels>0 && s.orientationTable){
                auto v=s.orientationTable[rng.index(axial::count)];
                if(rng.value()<s.normalModels*v.w){
                    auto n=normal(v),p=normal(a.position);
                    if(dot3(n,normal(a.viewing))<0)n=scale3(n,-1);
                    model.form=coeff(n,dot3(n,p));
                    model.center=coeff(p,1);
                }
            }
        }
        if(t<s.modeSeeds && trial[t].center.w>0)model=trial[t];
        candidate=model;
    }
    __syncthreads();
    float score=0;
    if(candidate.center.w>0){
        int offset=int((size_t(iter)*8191u)%s.poolSize);
        for(int slot=threadIdx.x;slot<s.tests;slot+=N){
            auto a=hits[(slot+offset)%s.poolSize];
            score+=a.support(candidate,s.distance);
        }
    }
    float value=sum<N>(score);
    if(threadIdx.x==0){
        candidate.stats.x=value;
        trial[t]=candidate;
    }
}
__global__ void selectTrial(const Surface* trial,Surface* dst,Settings s){
    int best=0;
    float peak=-1;
    for(int i=threadIdx.x;i<s.proposals;i+=blockDim.x) {
        float a=trial[i].stats.x;
        if(a>peak){peak=a;best=i;}
    }
    __shared__ float v[256];
    __shared__ int k[256];
    v[threadIdx.x]=peak;k[threadIdx.x]=best;
    for(int j=128;j;j/=2){
        __syncthreads();
        if(threadIdx.x<j){
            int a=threadIdx.x,b=a+j;
            if(v[b]>v[a] || (v[b]==v[a] && k[b]<k[a])){v[a]=v[b];k[a]=k[b];}
        }
    }
    if(!threadIdx.x)*dst=trial[k[0]];
}
struct Moment {float data[12];};
GD void axes(const Surface& s,float3& u,float3& v,float3& n) {
    n=normal(s.form);
    u=unit(cross3(n,fabsf(n.z)<.85f?upAxis(2):upAxis(1)));
    v=cross3(n,u);
}
__global__ void moments(const Hit* pool,const Surface* current,Moment* partial,Settings s,float threshold) {
    Surface a=*current;
    int i=threadIdx.x+blockIdx.x*blockDim.x;
    float3 u,v,n;axes(a,u,v,n);
    float3 pos=normal(a.center);
    float x=0,y=0,z=0,w=0,depth=0;
    if(i<s.poolSize){
        auto tie=pool[i];
        w=tie.support(a,threshold);
        auto p=minus3(normal(tie.position),pos);
        x=dot3(u,p);y=dot3(v,p);z=dot3(n,p);
        if(w>0)depth=1.f/tie.position.w;
    }
    Equations eq{};eq.add(x,y,z,w);
    float m[]={w,eq.x,eq.y,eq.z,eq.xx,eq.xy,eq.yy,eq.xz,eq.yz,w*depth,w*abs(z),w>0?1.f:0.f};
    #pragma unroll
    for(int j=0;j<12;j++){
        float value=sum<128>(m[j]);
        if(!threadIdx.x)partial[blockIdx.x].data[j]=value;
    }
}
__global__ void refinePlane(Surface* dst,const Moment* partial,int count,int final,Settings s){
    __shared__ Moment total;
    int k=threadIdx.x;
    if(k<12){
        float value=0;
        for(int i=0;i<count;i++)value+=partial[i].data[k];
        total.data[k]=value;
    }
    __syncthreads();
    if(k)return;
    auto& m=total.data;
    Equations eq{m[0],m[1],m[2],m[3],m[4],m[5],m[6],m[7],m[8]};
    auto a=*dst;
    float x,y,z;
    if(eq.w<8 || !eq.solve(x,y,z) || !isfinite(x+y+z)){
        if(final)*dst=Surface{};
        return;
    }
    float3 u,v,n;axes(a,u,v,n);
    float3 p=normal(a.center);
    float3 center=madd(u,eq.x/eq.w,madd(v,eq.y/eq.w,madd(n,eq.z/eq.w,p)));
    n=unit(madd(u,-x,madd(v,-y,n)));
    float r2=(eq.xx+eq.yy)/eq.w-(sqr(eq.x)+sqr(eq.y))/sqr(eq.w);
    float radius=sqrtf(fmaxf(0.f,r2));
    Surface next{coeff(n,dot3(n,center)),coeff(center,radius),
                 make_float4(m[11],m[9]/eq.w,m[10]/eq.w,eq.w)};
    if(final && (m[11]<fmaxf(15.f,s.poolSize*.0006f) || radius<next.stats.y*.012f))next={};
    *dst=next;
}
__global__ void consume(Hit* hits,const Surface* current,Settings s){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=s.poolSize || current->center.w==0)return;
    Hit a=hits[i];
    if(a.support(*current,s.distance*1.75f)>0)hits[i].viewing.w=0;
}
void discover(Geometry g,const Measure* ties,Surface* surfaces,Settings s) {
    Buffer<Hit> pool(s.poolSize);
    Buffer<int> ids(s.poolSize);
    Buffer<Surface> trials(s.proposals);
    int blocks=up(s.poolSize,128);
    Buffer<Moment> sums(blocks);
    drawTies<<<blocks,128>>>(g,ties,s,pool.get(),ids.get());
    for(int j=0;j<s.models;j++){
        if(s.modeSeeds)offset::propose<<<s.modeSeeds,offset::threads>>>(pool.get(),trials.get(),s,j);
        hypotheses<<<s.proposals,128>>>(g,ties,pool.get(),ids.get(),trials.get(),s,j);
        Surface* dst=surfaces+j;
        selectTrial<<<1,256>>>(trials.get(),dst,s);
        for(int k=0;k<4;k++){
            float dist=s.distance*(k==0?1.6f:k==1?1.2f:k==2?1.f:.8f);
            moments<<<blocks,128>>>(pool.get(),dst,sums.get(),s,dist);
            refinePlane<<<1,32>>>(dst,sums.get(),blocks,k==3,s);
        }
        consume<<<blocks,128>>>(pool.get(),dst,s);
    }
    CUDA(cudaGetLastError());
}
}
}

#include "spread.cuh"
#include "marginal.cuh"
#include "chart_flow.cuh"
#include "band.cuh"
#include "jet.cuh"
#include "region_height.cuh"
namespace idpe::adaptive {
void expand(const Geometry& g,const Geometry& native,Tiles t,Field in,Field out,pictures::Pictures& images,Settings s,Runtime& time,const std::string& dump,height::Plan plan){
    Buffer<Measure> samples(g.size());
    Buffer<Surface> planes(s.models);
    measure<<<g.blocks(),dim3(32,4)>>>(g,in,t,s,samples.get());
    time.mark("measure",g.step);
    discover(g,samples.get(),planes.get(),s);
    time.mark("consensus",g.step);
    if(s.profile || !dump.empty()){
        std::vector<Surface> info(s.models);
        planes.read(info.data());
        std::ofstream output;
        if(!dump.empty()){
            fs::create_directories(dump);
            output.open(fs::path(dump)/"world.txt");
        }
        for(int i=0;i<s.models;i++){
            auto z=info[i];
            auto print=[&](std::ostream& f){
                f<<"surface "<<i;
                for(auto q:{z.form,z.center,z.stats})f<<" "<<q.x<<" "<<q.y<<" "<<q.z<<" "<<q.w;
                f<<"\n";
            };
            if(s.profile)print(std::cout);
            if(output)print(output);
        }
    }
    atlas::Storage map;
    if(s.atlas){
        map.build(g,samples.get(),planes.get(),s);
        time.mark("atlas",g.step);
        if(s.flow)flow::improve(native,g,in,planes.get(),map,s,time);
    }
    int step=1<<std::max(0,4-g.step);
    Lattice grid{up(g.w,step),up(g.h,step),g.m,s.models,step};
    int n=grid.count();
    Buffer<__half2> votes(size_t(n)*s.models),tmp(size_t(n)*s.models);
    Buffer<float> guide(n);
    Buffer<Winner> chosen(n),next(n);
    dim3 block(32,4);
    PlanarColor src{images.raw.get(),images.stride(),images.w,images.h};
    envelope::Storage bounds;
    if(s.envelope>0){
        bounds.fit(g,planes.get(),samples.get(),src,s);
        time.mark("envelope",g.step);
    }
    histogram::Storage colors;
    if(s.histogram>0){
        colors.build(g,samples.get(),planes.get(),src,s);
        time.mark("histogram",g.step);
    }
    if(s.appearance>0 || s.histogram>0 || s.envelope>0)gatherEvidence<true><<<grid.grid(s.models),block>>>(g,t,grid,planes.get(),samples.get(),votes.get(),guide.get(),s,src,colors.view(),bounds.data.get());
    else gatherEvidence<false><<<grid.grid(s.models),block>>>(g,t,grid,planes.get(),samples.get(),votes.get(),guide.get(),s,src,colors.view(),bounds.data.get());
    time.mark("gather",g.step);
    for(int j:{1,2,4,8,16,8,4,2,1}){
        combine<<<grid.grid(s.models),block>>>(grid,votes.get(),tmp.get(),guide.get(),j);
        std::swap(votes,tmp);
    }
    if(s.surfaceEvidence){
        Buffer<visibility::List> lists(n);
        classifyTiles<true><<<grid.grid(1),block>>>(g,grid,planes.get(),votes.get(),chosen.get(),s,map.view(),lists.get());
        time.mark("spread",g.step);
        visibility::Footprint f{native,{s.surfaceLevels[0],s.surfaceLevels[1],s.surfaceLevels[2]}};
        visibility::reconsider<<<dim3(up(grid.w,2),up(grid.h,4),g.m),block>>>(
                g,grid,planes.get(),lists.get(),chosen.get(),f,s);
        time.mark("surface_evidence",g.step);
    }else{
        classifyTiles<false><<<grid.grid(1),block>>>(g,grid,planes.get(),votes.get(),chosen.get(),s,map.view());
        time.mark("spread",g.step);
    }
    for(int j=0;j<s.consensus;j++) {
        updateModels<<<grid.grid(1),block>>>(g,grid,t,planes.get(),chosen.get(),next.get(),s);
        std::swap(chosen,next);
    }
    Buffer<uchar> group((s.band || s.jet || plan.mode)?g.size():0);
    if(s.appearance>0 || s.histogram>0 || s.envelope>0)applyModels<true><<<g.blocks(),block>>>(g,grid,t,planes.get(),chosen.get(),samples.get(),in,out,s,src,map.view(),colors.view(),group.get());
    else applyModels<false><<<g.blocks(),block>>>(g,grid,t,planes.get(),chosen.get(),samples.get(),in,out,s,src,map.view(),colors.view(),group.get());
    time.mark("assign",g.step);
    if(plan.mode)height::solve({g,planes.get(),group.get(),in,out,plan},time);
    if(s.jet)jet::fit(g,in,out,planes.get(),samples.get(),group.get(),s,time);
    if(s.band)band::test(g,native,in,out,t,group.get(),s,time);
}
}
