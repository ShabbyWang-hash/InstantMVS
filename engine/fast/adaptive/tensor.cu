// A warp scores 16 nearby weak rays against eight shared planes. The
// scalar control and both MMA paths use the same candidates, camera
// projections, bilateral weights, finalist comparison and write policy.
#include "ncc.cuh"
#include "moments.cuh"
namespace idpe::adaptive {
namespace panels {
constexpr unsigned full=0xffffffff;
struct Hit {
    float4 p;   // inverse depth at the tile origin and the two slopes
    int x,y;
    float center;
    bool strong;
};
struct Panel {
    Hit hit[8];
    int anchor[8],best[3][16],slot[8];
    float remote[8][16][8];
};
GD float fold(float x){
    x=fminf(x,__shfl_xor_sync(full,x,1));
    return fminf(x,__shfl_xor_sync(full,x,2));
}
// Search eight sectors. Stop at a luma barrier and rank by strength,
// continuity, proximity and the incoming multiview score.
GD void gather(Panel& panel,Ray o,int lane,Field in,unsigned seed){
    int k=lane>>2,t=lane&3;
    Random rnd(seed^unsigned(k*72913+t*7193));
    float phase=.7853981634f*k+(rnd.value()-.5f)*.74f;
    float dx,dy;
    __sincosf(phase,&dy,&dx);
    int u=clipped(o.x+1+(t&1),o.g.w),v=clipped(o.y+1+(t>>1),o.g.h);
    int pos=o.g.at(o.ref,u,v);
    float prev=o.g.gray(o.ref,u,v),mid=prev;
    float best=10.f,edge=0;
    #pragma unroll 1
    for(int d=3;d<113;d+=d<16?2:d<46?4:8){
        int x=__float2int_rn(u+dx*d),y=__float2int_rn(v+dy*d);
        if(!o.g.in(x,y))break;
        float a=o.g.gray(o.ref,x,y);
        edge=fmaxf(edge,fabsf(a-prev));prev=a;
        if(edge>48)break;
        int i=o.g.at(o.ref,x,y);
        if(in.quality[i]<128)continue;
        best=.22f*in.plane[i].w+.004f*d+.012f*edge+.009f*fabsf(a-mid);
        pos=i;u=x;v=y;break;
    }
    if(best>=10)best+=rnd.value();
    float low=fold(best);
    unsigned ok=__ballot_sync(full,best==low);
    if(__ffs((ok>>(4*k))&15)-1==t){
        int x=u-o.x,y=v-o.y;
        panel.hit[k]={move(in.plane[pos],-x,-y),x,y,o.g.gray(o.ref,u,v),best<10};
    }
}
// Every strong support carries a local plane and the depths of the other
// supports supply a geometric consensus. Rank the patch centers by the
// number of votes so weak regions can borrow a coherent surface.
GD int supports(Panel& p,int lane,Settings s){
    auto a=p.hit[lane%8];
    float value=0;
    #pragma unroll
    for(int j=0;j<8;j++){
        auto q=p.hit[j];
        if(!q.strong)continue;
        float v=move(q.p,q.x,q.y).x;
        float delta=move(a.p,q.x,q.y).x-v;
        value+=fmaxf(0.f,1.f-sqr(delta/(v*s.anchorTol)));
    }
    value+=.4f-.1f*fminf(a.p.w,2.f);
    if(!a.strong || lane>=8)value=-1;
    int count=0;
    #pragma unroll 1
    for(int i=0;i<s.tensorPatches;i++){
        float high=value;
        #pragma unroll
        for(int j=4;j;j/=2)high=fmaxf(high,__shfl_xor_sync(full,high,j));
        unsigned candidates=__ballot_sync(full,value>0 && value==high);
        if(!candidates)break;
        int k=__ffs(candidates)-1;
        if(k==lane){p.anchor[count]=k;value=-1;}
        count++;
    }
    __syncwarp();
    return count;
}
GD float factor(float center,Hit z){
    return __expf(-fabsf(z.center-center)/28.f-.009f*sqrtf(float(z.x*z.x+z.y*z.y)));
}
GD float2 sample(Geometry g,int ref,int x,int y,int k,int step){
    return make_float2(g.gray(ref,x+moments::dx(k,step),y+moments::dy(k,step)),
                       g.gray(ref,x+moments::dx(k+1,step),y+moments::dy(k+1,step)));
}
GD float2 delta(Geometry g,int ref,Warp h,int k,int step){
    if(!h.valid(g))return make_float2(0,0);
    float c=g.grayAt(ref,h.h);
    auto u=h.at(moments::dx(k,step),moments::dy(k,step));
    auto v=h.at(moments::dx(k+1,step),moments::dy(k+1,step));
    return make_float2(g.grayAt(ref,u)-c,g.grayAt(ref,v)-c);
}
GD int winner(float x,float y,int lane){
    int t=2*(lane&3);
    float v=fminf(x,y);
    int k=t+int(y<x);
    #pragma unroll
    for(int j=1;j<4;j*=2){
        float z=__shfl_xor_sync(full,v,j);
        int q=__shfl_xor_sync(full,k,j);
        if(z<v || (z==v && q<k)){k=q;v=z;}
    }
    return k;
}
GD float4 get(Panel& p,int j,int row,int col){
    return make_float4(p.remote[j][row][col],p.remote[j][row][col+1],
                       p.remote[j][row+8][col],p.remote[j][row+8][col+1]);
}
GD void put(Panel& p,int j,int row,int col,float4 x){
    p.remote[j][row][col]=x.x;p.remote[j][row][col+1]=x.y;
    p.remote[j][row+8][col]=x.z;p.remote[j][row+8][col+1]=x.w;
}
GD void add(float4& cost,float2 w,float4 d){
    cost.x+=w.x*d.x;cost.y+=w.x*d.y;
    cost.z+=w.y*d.z;cost.w+=w.y*d.w;
}
GD void combine(Panel& panel,int j,int row,int col,float4 cost,float2 weight,float4& total){
    cost.x/=weight.x;cost.y/=weight.x;
    cost.z/=weight.y;cost.w/=weight.y;
    put(panel,j,row,col,cost);
    // Only the preliminary ranking omits the central patch.
    total.x-=__expf(-5.f*cost.x);total.y-=__expf(-5.f*cost.y);
    total.z-=__expf(-5.f*cost.z);total.w-=__expf(-5.f*cost.w);
}
template<int Mode,int Order>
GD void rank(Panel& panel,Ray o,int lane,Settings s,int n,int count){
    int row=lane>>2,col=2*(lane&3);
    auto a=panel.hit[row].p;
    float q0=o.g.gray(o.ref,o.x+(row&3),o.y+(row>>2));
    float q1=o.g.gray(o.ref,o.x+(row&3),o.y+(row>>2)+2);
    float4 total{};
    int step=s.anchorSpace;
    if constexpr(Order==0){
        #pragma unroll 1
        for(int j=0;j<n;j++){
            const auto& link=o.node().link[panel.slot[j]];
            Warp H(o,a,link);
            float4 cost{};float2 weight{};
            #pragma unroll 1
            for(int m=0;m<count;m++){
                auto z=panel.hit[panel.anchor[m]];
                auto raw=sample(o.g,o.ref,o.x+z.x,o.y+z.y,col,step);
                auto weights=moments::setup(q0,q1,raw,z.center,step);
                Warp h=H;h.h=H.at(z.x,z.y);
                auto b=delta(o.g,link.other,h,col,step);
                float4 d=moments::product<Mode>(weights,b);
                float2 w={factor(q0,z),factor(q1,z)};
                weight.x+=w.x;weight.y+=w.y;
                add(cost,w,d);
            }
            combine(panel,j,row,col,cost,weight,total);
        }
    }else{
        // Reuse the two rows of bilateral weights, centered contrasts and
        // support distances across every camera. Each lane owns disjoint
        // accumulators until the closing sync. Order 1 uses the shared
        // output as scratch. Order 2 keeps up to four cameras in registers.
        float4 held[4]{};
        float2 weight{};
        #pragma unroll 1
        for(int m=0;m<count;m++){
            auto z=panel.hit[panel.anchor[m]];
            auto raw=sample(o.g,o.ref,o.x+z.x,o.y+z.y,col,step);
            auto weights=moments::setup(q0,q1,raw,z.center,step);
            float2 w={factor(q0,z),factor(q1,z)};
            weight.x+=w.x;weight.y+=w.y;
            #pragma unroll
            for(int j=0;j<(Order==2?4:n);j++){
                if constexpr(Order==2)if(j>=n)continue;
                const auto& link=o.node().link[panel.slot[j]];
                Warp H(o,a,link);
                Warp h=H;h.h=H.at(z.x,z.y);
                auto b=delta(o.g,link.other,h,col,step);
                float4 d=moments::product<Mode>(weights,b);
                if constexpr(Order==2)add(held[j],w,d);
                else{
                    float4 cost=m?get(panel,j,row,col):float4{};
                    add(cost,w,d);
                    put(panel,j,row,col,cost);
                }
            }
        }
        #pragma unroll
        for(int j=0;j<(Order==2?4:n);j++){
            if constexpr(Order==2)if(j>=n)continue;
            float4 cost=Order==2?held[j]:get(panel,j,row,col);
            combine(panel,j,row,col,cost,weight,total);
        }
    }
    #pragma unroll 1
    for(int rank=0;rank<s.tensorFinalists;rank++){
        int a0=winner(total.x,total.y,lane),a1=winner(total.z,total.w,lane);
        if(!col){panel.best[rank][row]=a0;panel.best[rank][row+8]=a1;}
        if(col==a0)total.x=10;
        if(col+1==a0)total.y=10;
        if(col==a1)total.z=10;
        if(col+1==a1)total.w=10;
    }
    __syncwarp();
}
GD float assess(Panel& panel,Ray o,Ray r,float4 a,Field in,Settings s,int row,int proposal,int n,int count,unsigned& mask){
    float4 p=move(a,r.x-o.x,r.y-o.y);
    if(!legal(r,p))return 2.f;
    Patch<6> center(r);
    Summary votes;
    #pragma unroll 1
    for(int j=0;j<n;j++){
        int slot=panel.slot[j];
        const auto& link=r.node().link[slot];
        Warp H(o,a,link);
        Warp h=H;h.h=H.at(r.x-o.x,r.y-o.y);
        float value=2;
        if(h.valid(o.g)){
            float local=center.score(o.g,link.other,h),remote;
            if(proposal>=0)remote=panel.remote[j][row][proposal];
            else {
                float sum=0,weight=0;
                #pragma unroll 1
                for(int k=0;k<count;k++){
                    auto z=panel.hit[panel.anchor[k]];
                    Ray q{o.g,o.x+z.x,o.y+z.y,o.ref};
                    Patch<3> patch(q,s.anchorSpace,r.gray());
                    Warp g=H;g.h=H.at(z.x,z.y);
                    float w=factor(r.gray(),z);
                    sum+=w*patch.score(q.g,link.other,g,s.anchorSpace);weight+=w;
                }
                remote=sum/weight;
            }
            value=.25f*local+.75f*remote;
            if(s.geometry>0)value+=s.geometry*geom(r,in,link,h.h);
        }
        votes.add(value,slot);
    }
    mask=votes.views();
    return votes.total(n,s.visibility);
}
template<int Mode,int Order>
__global__ void work(Geometry g,Tiles t,Field in,Field out,Settings s,int it){
    __shared__ Panel panels[4];
    auto& panel=panels[threadIdx.y];
    int lane=threadIdx.x,shift=(it&1)*2;
    int tile=blockIdx.x*4+threadIdx.y;
    int ox=tile*4-shift,oy=int(blockIdx.y)*4-shift;
    if(ox>=g.w)return;
    Ray o{g,ox,oy,int(blockIdx.z)};
    int row=lane>>1,x=row&3,y=row>>2;
    Ray r{g,ox+x,oy+y,o.ref};
    bool inside=g.in(r.x,r.y);
    int i=inside?r.id():0;
    int label=in.quality[i];
    bool weak=inside && label<128;
    if(inside && !(lane&1))out.set(i,in.plane[i],in.views[i],label);
    if(!__any_sync(full,weak))return;
    int n=min(t.count,r.lens().count);
    if(lane<n)panel.slot[lane]=t.at(r.ref,clipped(ox+2,g.w),clipped(oy+2,g.h),lane);
    gather(panel,o,lane,in,s.seed^g.at(r.ref,clipped(ox,g.w),clipped(oy,g.h))^unsigned(it*71887));
    __syncwarp();
    int count=supports(panel,lane,s);
    if(count<2 || !n)return;
    rank<Mode,Order>(panel,o,lane,s,n,count);
    // First pair tests incumbent and winner. The optional second pair
    // checks the next one or two proposals. Preserve the original margin
    // against the incumbent, breaking ties by the remote rank.
    float base=2,next=2;
    int winnerID=0;
    unsigned views=0;
    #pragma unroll 1
    for(int pair=0;pair<(s.tensorFinalists+2)/2;pair++){
        int rank=2*pair+(lane&1)-1;
        bool valid=rank<s.tensorFinalists;
        int k=rank<0?-1:valid?panel.best[rank][row]:0;
        auto a=k<0?move(in.plane[i],-x,-y):panel.hit[k].p;
        unsigned mask=0;
        float v=weak && valid?assess(panel,o,r,a,in,s,row,k,n,count,mask):2.f;
        float other=__shfl_xor_sync(full,v,1);
        unsigned votes=__shfl_xor_sync(full,mask,1);
        int second=__shfl_xor_sync(full,k,1);
        if(!pair){base=v;next=other;views=votes;winnerID=second;}
        else{
            if(mask && (!views || v<next)){next=v;views=mask;winnerID=k;}
            if(votes && (!views || other<next)){next=other;views=votes;winnerID=second;}
        }
    }
    if(weak && !(lane&1) && next+s.tensorMargin<base && views){
        auto chosen=move(panel.hit[winnerID].p,x,y);
        if(!legal(r,chosen))return;
        chosen.w=next;
        out.set(i,chosen,views,next<.36f?122:0);
    }
}
template<int Mode>
void launch(dim3 grid,dim3 block,Geometry g,Tiles t,Field in,Field out,Settings s,int it){
    switch(s.tensorOrder){
    case 0:work<Mode,0><<<grid,block>>>(g,t,in,out,s,it);break;
    case 1:work<Mode,1><<<grid,block>>>(g,t,in,out,s,it);break;
    case 2:work<Mode,2><<<grid,block>>>(g,t,in,out,s,it);break;
    }
}
}
void tensorScan(Geometry g,Tiles t,Field in,Field out,Settings s,int it){
    int shift=it%2?2:0;
    dim3 grid(up(g.w+shift,16),up(g.h+shift,4),g.m),block(32,4);
    switch(s.tensor){
    case 1:panels::launch<1>(grid,block,g,t,in,out,s,it);break;
    case 2:panels::launch<2>(grid,block,g,t,in,out,s,it);break;
    case 3:panels::launch<3>(grid,block,g,t,in,out,s,it);break;
    }
    CUDA(cudaGetLastError());
}
}
