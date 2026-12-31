#include <cstring>
#include <type_traits>
// Share physical plane proposals over image neighborhoods. Each tile can
// either evaluate the projective lookup at every tap or compute the exact
// same sample coordinates once per plane, camera and lattice location.
// The two schedulers share every candidate, bilateral and comparison.
#include "ncc.cuh"
namespace idpe::adaptive {
namespace sharing {
constexpr int side=16,halo=5,span=side+2*halo;
constexpr unsigned full=0xffffffff;
struct Seed {float4 p;int u,v;float luma;int quality;};
struct Tile {
    Seed seed[16];

    float cost[side][side];
    int slots[8];
};
// A separate election in each 8 x 4 region uses the previous immutable
// field. A second set of elections covers the eight adjacent blocks.
GD void elect(Tile& tile,Geometry g,int ref,int ox,int oy,Field in,unsigned seed){
    int lane=threadIdx.x%32,k=threadIdx.x/32;
    int ax=(k&1)*8+(lane%8),ay=(k>>1)*4+(lane>>3);
    int dx=k<2?0:(k&1?1:-1);
    int dy=k<2?(k?1:-1):k<4?0:k<6?-1:1;
    #pragma unroll
    for(int outer=0;outer<2;outer++){
        int u=outer?4+(lane%8)+dx*side:ax;
        int v=outer?6+(lane>>3)+dy*side:ay;
        int x=clipped(ox+u,g.w),y=clipped(oy+v,g.h);
        int i=g.at(ref,x,y);
        auto p=in.plane[i];
        int quality=in.quality[i];
        float value=fminf(3.f,fmaxf(0.f,p.w));
        value+=.11f*float(mix32(seed^i)&65535u)/65536.f;
        if(quality>=128)value*=.5f;
        else if(quality==0)value+=.07f;
        unsigned rank=__float2uint_rn(value*65536.f)*32+lane;
        unsigned best=__reduce_min_sync(full,rank);
        if(best==rank){
            auto& s=tile.seed[k+8*outer];
            s.u=x-ox;s.v=y-oy;s.quality=quality;s.luma=g.gray(ref,x,y);
            s.p=move(p,-s.u,-s.v);
        }
    }
}
// The consumer warp spans two rows of 16 rays. For a fixed integer
// offset a pitch of 16 mod 32 assigns the rows disjoint banks. Two
// buffers allow the next view to start without a second block barrier.
template<int Layout> struct Lattice {
    static constexpr int pitch=Layout?48:span;
    static constexpr int buffers=Layout>=2?2:1;
    float warped[buffers][span*pitch];
};
struct Projector {
    const Warp& H;
    Geometry g;
    int view;
    float* pixels;
    int pitch;
    // Project exactly the same integer lattice position whether evaluated
    // by a tile producer or by a patch consumer. Do not let address
    // arithmetic contract at different points in these two call sites.
    GD float3 at(int u,int v)const{
        return make_float3(
            __fmaf_rn(H.a.x,u,__fmaf_rn(H.b.x,v,H.h.x)),
            __fmaf_rn(H.a.y,u,__fmaf_rn(H.b.y,v,H.h.y)),
            __fmaf_rn(H.a.z,u,__fmaf_rn(H.b.z,v,H.h.z)));
    }
    GD float get(int u,int v)const{
        auto q=at(u,v);
        float x=__fadd_rn(.5f,__fdividef(q.x,q.z));
        float y=__fadd_rn(.5f,__fdividef(q.y,q.z));
        return tex2DLayered<float>(g.image,x,y,view);
    }
    GD void render()const{
        #pragma unroll
        for(int i=int(threadIdx.x);i<span*span;i+=side*side){
            int u=i%span,v=i/span;
            pixels[v*pitch+u]=get(u-halo,v-halo);
        }
        __syncthreads();
    }
};
template<bool Cached>
GD float fetch(const Tile& tile,const Projector& proj,int u,int v){
    if constexpr(Cached)return proj.pixels[(v+halo)*proj.pitch+u+halo];
    else return proj.get(u,v);
}
template<int D,bool Cached>
GD float cost(const Tile& tile,const Projector& proj,const Patch<D>& data,int x,int y){
    if(data.contrast<1.e-5f)return 2.f;
    auto H=proj.H;
    H.h=proj.at(x,y);
    if(!H.valid(proj.g))return 2.f;
    float center=fetch<Cached>(tile,proj,x,y);
    float mean=0,sum=0,cross=0;
    #pragma unroll
    for(int k=0;k<D*D;k++){
        int u=x+Patch<D>::loc(k%D,halo),v=y+Patch<D>::loc(k/D,halo);
        float a=fetch<Cached>(tile,proj,u,v)-center;
        mean=__fmaf_rn(data.mass[k],a,mean);
        sum=__fmaf_rn(__fmul_rn(data.mass[k],a),a,sum);
        cross=__fmaf_rn(data.ref[k],a,cross);
    }
    float var=__fmaf_rn(-__fmul_rn(data.sum,mean),mean,sum);
    return var>1.e-5f?clampf(__fmaf_rn(-cross,rsqrtf(var),1.f),0.f,2.f):2.f;
}
struct Pair {int a,b;};
GD Pair remote(const Tile& tile,int x,int y,float center){
    int first=-1,second=-1;
    float best=100,alt=100;
    #pragma unroll
    for(int k=0;k<8;k++){
        auto& q=tile.seed[k];
        int dx=x-q.u,dy=y-q.v;
        float d2=dx*dx+dy*dy;
        if(q.quality<128 || d2<9 || q.u<0 || q.v<0 || q.u>=side || q.v>=side)continue;
        float score=.0008f*d2+.033f*fabsf(q.luma-center)+q.p.w;
        if(score<best){
            second=first;alt=best;first=k;best=score;
        }else if(score<alt){second=k;alt=score;}
    }
    return {first,second};
}
struct Remote {
    Patch<3> sample[2];
    GD void prepare(const Tile& tile,Pair extra,Ray r,int x,int y,float center){
        #pragma unroll
        for(int k=0;k<2;k++){
            int index=k?extra.b:extra.a;
            if(index<0)continue;
            auto q=tile.seed[index];
            Ray other{r.g,r.x+q.u-x,r.y+q.v-y,r.ref};
            sample[k]=Patch<3>(other,halo,center);
        }
    }
};
template<bool Cached,bool Weak,bool Prepared>
GD float score(const Tile& tile,const Projector& proj,const Patch<6>& patch,
                Pair extra,Ray r,int x,int y,float center,const Remote& data){
    float value=cost<6,Cached>(tile,proj,patch,x,y);
    if constexpr(Weak){
        float sum=0;int n=0;
        #pragma unroll
        for(int j=0;j<2;j++){
            int index=j?extra.b:extra.a;
            if(index<0)continue;
            auto q=tile.seed[index];
            if(!r.g.contains(proj.at(q.u,q.v)))continue;
            if constexpr(Prepared){
                sum+=cost<3,Cached>(tile,proj,data.sample[j],q.u,q.v);
            }else{
                Ray other{r.g,r.x+q.u-x,r.y+q.v-y,r.ref};
                Patch<3> sample(other,halo,center);
                sum+=cost<3,Cached>(tile,proj,sample,q.u,q.v);
            }
            n++;
        }
        if(n)value=.25f*value+.75f*(sum/n);
    }
    return value;
}
#include "luma.cuh"
template<bool Weak,bool Smooth,int Layout,int Luma=0,int N=2>
__global__ void scan(Geometry g,Tiles t,Field in,Field out,Settings s,int it,luma::Counter* stats=nullptr){
    __shared__ Tile tile;
    __shared__ Lattice<Layout> lattice;
    using Storage=std::conditional_t<Luma==4,luma::Pool,luma::Table>;
    __shared__ std::conditional_t<(Luma!=0),Storage,luma::None> moments;
    luma::Program<N> plan;
    constexpr bool Prepared=Weak && Layout>=3;
    constexpr int buffers=Lattice<Layout>::buffers;
    int lane=threadIdx.x;
    int ref=blockIdx.z;
    int shift=it%2?side/2:0;
    int ox=side*int(blockIdx.x)-shift,oy=side*int(blockIdx.y)-shift;
    int x=lane%side,y=lane/side;
    Ray r{g,ox+x,oy+y,ref},origin{g,ox,oy,ref};
    bool active=g.in(r.x,r.y);
    if(lane<t.count)tile.slots[lane]=t.at(ref,clipped(ox+8,g.w),clipped(oy+8,g.h),lane);
    elect(tile,g,ref,ox,oy,in,s.seed+unsigned(it)*831617u);
    __syncthreads();
    int n=min(t.count,r.lens().count);
    int i=active?r.id():0;
    int quality=in.quality[i];
    float center=r.gray();
    Patch<6> patch(r);
    Pair extra{-1,-1};
    if constexpr(Weak && N==2)if(active && quality<128)extra=remote(tile,x,y,center);
    if constexpr(Luma>=2)plan.init(moments,tile,origin,x,y,center,extra,active && quality<128);
    Remote data;
    if constexpr(Prepared)data.prepare(tile,extra,r,x,y,center);
    auto initial=in.plane[i];
    Best best(initial,in.views[i]);
    float before=2.f;
    int label=-1;
    // The incumbent is unique per query. Its costs use the same selected
    // anchor centers and reference-dependent weights as the challengers.
    #pragma unroll 1
    for(int turn=-1;turn<s.sharedPlanes;turn++){
        int k=turn<0?0:(turn%2?8:0)+((turn/2*5+it)%8);
        auto a=turn<0?move(initial,-x,-y):tile.seed[k].p;
        auto p=turn<0?initial:move(a,x,y);
        bool valid=active && legal(r,p);
        Summary votes;
        #pragma unroll 1
        for(int j=0;j<n;j++){
            int slot=tile.slots[j];
            auto& link=r.node().link[slot];
            Warp H(origin,a,link);
            // Advance across plane boundaries even with an odd view count.
            int which=(turn*n+j)&(buffers-1);
            Projector proj{H,g,link.other,lattice.warped[which],Lattice<Layout>::pitch};
            // One compiled kernel per scoring rule avoids changing the
            // arithmetic of eligibility checks, priors or candidate ties.
            bool reuse=(s.sharedMode!=1 && s.sharedMode!=5) && turn>=0;
            if(reuse){
                proj.render();
                if constexpr(Luma>=2)plan.publish(moments,tile,proj);
            }
            auto h=proj.at(x,y);
            float value=2;
            if(valid && g.contains(h)){
                if constexpr(Luma){
                    value=reuse?luma::evaluate<true,Luma,N>(tile,proj,patch,extra,origin,x,y,center,quality<128,moments,plan,stats):
                                luma::evaluate<false,0,N>(tile,proj,patch,extra,origin,x,y,center,quality<128,moments,plan,nullptr);
                }else value=reuse?score<true,Weak,Prepared>(tile,proj,patch,extra,r,x,y,center,data):
                            score<false,Weak,Prepared>(tile,proj,patch,extra,r,x,y,center,data);
                if(value<2 && s.geometry>0)value+=s.geometry*geom(r,in,link,h);
            }
            votes.add(value,slot);
            if(reuse && buffers==1)__syncthreads();
        }
        float v=valid?votes.total(n,s.visibility):2.f;
        if(turn<0){
            best.p.w=v;before=v;
            continue;
        }
        if constexpr(Smooth){
            // A local vote on cost improvement is less sensitive to one
            // anomalous correspondence. Never borrow across a large jump.
            tile.cost[y][x]=valid?clampf(v-before,-.35f,.35f):0.f;
            __syncthreads();
            float take=0,weight=0;
            #pragma unroll
            for(int j=0;j<8;j++){
                int u=x+(j<2?0:j&1?3:-3);
                int b=y+(j<2?(j?3:-3):j<4?0:j<6?-3:3);
                if(unsigned(u)>=side || unsigned(b)>=side)continue;
                float diff=fabsf(g.gray(ref,ox+u,oy+b)-center);
                float w=__expf(-.06f*diff);
                take+=w*tile.cost[b][u];weight+=w;
            }
            v+=.65f*take/(weight+1.e-4f);
            __syncthreads();
        }
        if(valid && v+(label<0?s.sharedMargin:0)<best.p.w){
            p.w=v;best.p=p;best.mask=votes.views();label=k;
        }
    }
    if(active){
        if(label<0)out.set(i,initial,in.views[i],quality);
        else{
            int q=quality;
            if(fabsf(initial.x-best.p.x)>initial.x*.003f)q=best.p.w<.38f?122:0;
            best.p.w=fmaxf(best.p.w,0);
            out.set(i,best.p,best.mask,q);
        }
    }
}
}
template<int Layout>
static void launchSharing(Geometry g,Tiles t,Field in,Field out,Settings s,int it){
    int d=sharing::side,shift=it%2?d/2:0;
    dim3 blocks(up(g.w+shift,d),up(g.h+shift,d),g.m);
    switch(s.sharedMode){
    case 1:case 2:sharing::scan<false,false,Layout><<<blocks,256>>>(g,t,in,out,s,it);break;
    case 4:sharing::scan<true,true,Layout><<<blocks,256>>>(g,t,in,out,s,it);break;
    case 3:case 5:sharing::scan<true,false,Layout><<<blocks,256>>>(g,t,in,out,s,it);break;
    }
    CUDA(cudaGetLastError());
}
template<int N>
static void launchLuma(Geometry g,Tiles t,Field in,Field out,Settings s,int it){
    int d=sharing::side,shift=it%2?d/2:0;
    dim3 blocks(up(g.w+shift,d),up(g.h+shift,d),g.m);
    using Count=sharing::luma::Counter;
    Buffer<Count> stats;
    if(s.sharedLuma==3){stats.reset(5);stats.fill();}
    if(s.sharedLuma==1)sharing::scan<true,false,2,1,N><<<blocks,256>>>(g,t,in,out,s,it,nullptr);
    else if(s.sharedLuma==4)sharing::scan<true,false,2,4,N><<<blocks,256>>>(g,t,in,out,s,it,nullptr);
    else if(s.sharedLuma==3)sharing::scan<true,false,2,3,N><<<blocks,256>>>(g,t,in,out,s,it,stats.get());
    else sharing::scan<true,false,2,2,N><<<blocks,256>>>(g,t,in,out,s,it,stats.get());
    CUDA(cudaGetLastError());
    if(s.sharedLuma==3){
        Count a[5];stats.read(a);
        unsigned u=unsigned(a[3]);float e;
        std::memcpy(&e,&u,sizeof(e));
        std::cout<<"luma samples above1e4 above1e2 max nonfinite "<<a[0]<<" "<<a[1]<<" "<<a[2]<<" "<<e<<" "<<a[4]<<std::endl;
    }
}
void sharedScan(Geometry g,Tiles t,Field in,Field out,Settings s,int it){
    if(s.sharedLuma){
        if(s.sharedAnchors==8)launchLuma<8>(g,t,in,out,s,it);
        else launchLuma<2>(g,t,in,out,s,it);
        return;
    }
    switch(s.sharedLayout){
    case 0:launchSharing<0>(g,t,in,out,s,it);break;
    case 1:launchSharing<1>(g,t,in,out,s,it);break;
    case 2:launchSharing<2>(g,t,in,out,s,it);break;
    case 3:launchSharing<3>(g,t,in,out,s,it);break;
    }
}
}
