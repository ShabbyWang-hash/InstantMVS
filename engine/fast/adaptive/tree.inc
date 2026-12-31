// Adaptive dyadic tangent field. The expensive image pass solves three
// unknowns per retained spatial region, with a warp sharing all its evidence.
namespace plane_tree {
using namespace idpe::adaptive::coalescence;
struct Element {Chart p;unsigned mask;int internal;};
struct Job {int index,level,reference,x,y;};
struct Layout {
    int width[6]{},height[6]{},base[6]{},count=0;
    Element* node=nullptr;
    __host__ Layout(Geometry grid,int depth){
        for(int i=0;i<=depth;i++){
            width[i]=up(grid.w,1<<i);height[i]=up(grid.h,1<<i);
            base[i]=count;count+=grid.m*width[i]*height[i];
        }
    }
    GD int at(int d,int ref,int x,int y)const{
        return base[d]+(ref*height[d]+y)*width[d]+x;
    }
};
__global__ void initial(Geometry g,Field seed,Layout t){
    auto r=threadRay(g);
    if(!g.in(r.x,r.y))return;
    int i=r.id();auto p=seed.plane[i];
    t.node[i]={{p.x,p.y,p.z},seed.views[i],0};
}
GD bool acceptable(Chart p,const Lens& l,float sz) {
    return coalescence::legal(p,.5f*(sz-1),l.fx,l.fy,l.lo,l.hi);
}
GD float sensitivity(const Node& row,float x,float y,float rho){
    float rate=0;
    for(int i=0;i<min(3,row.lens.count);i++){
        auto& pair=row.link[i];
        float3 h=pair.project(x,y,rho);
        if(h.z>.05f)rate=fmaxf(rate,pair.sensitivity(h));
    }
    return rate;
}
__global__ void combine(Geometry g,Layout t,Plan plan,int d){
    int x=blockDim.x*blockIdx.x+threadIdx.x;
    int y=blockDim.y*blockIdx.y+threadIdx.y;
    int ref=blockIdx.z;
    if(x>=t.width[d]||y>=t.height[d])return;
    int id=t.at(d,ref,x,y);
    Element parent={{0.f,0.f,0.f},0,1};
    float spacing=float(1<<(d-1));
    bool valid=2*x+1<t.width[d-1] && 2*y+1<t.height[d-1];
    if(valid){
        Chart input[4];unsigned mask=0;
        #pragma unroll
        for(int i=0;i<4;i++){
            auto child=t.node[t.at(d-1,ref,2*x+(i&1),2*y+(i>>1))];
            valid&=!child.internal;
            input[i]=child.p;mask|=child.mask;
        }
        if(valid){
            auto& row=g.nodes[ref];
            float u=(x+.5f)*2*spacing-.5f,v=(y+.5f)*2*spacing-.5f;
            float scale=sensitivity(row,u,v,input[0].z)*(1<<g.step);
            auto merged=merge(input,spacing,spacing*plan.spread,scale,plan.method);
            // Limit the RMS shift in original image pixels. Once a child
            // rejected a merge, do not merge across its known discontinuity.
            if(scale>0 && merged.loss<=4.f*plan.threshold*plan.threshold &&
                 acceptable(merged.p,row.lens,2*spacing))
                parent={merged.p,mask,0};
        }
    }
    t.node[id]=parent;
}
__global__ void select(Geometry g,Layout t,int maxlevel,int* owner,Job* jobs,int* counters){
    auto r=threadRay(g);
    if(!g.in(r.x,r.y))return;
    int index=r.id(),d=0;
    for(int j=1;j<=maxlevel;j++){
        int q=t.at(j,r.ref,r.x>>j,r.y>>j);
        if(t.node[q].internal)break;
        index=q;d=j;
    }
    owner[r.id()]=index;
    if(!((r.x|r.y)&((1<<d)-1))){
        int k=atomicAdd(counters,1);
        atomicAdd(counters+1+d,1);
        jobs[k]={index,d,r.ref,r.x,r.y};
    }
}
GD float add(float x){
    for(int i=16;i;i>>=1)x+=__shfl_down_sync(0xffffffffu,x,i);
    return x;
}
GD float4 plane(Chart p){return make_float4(p.z,p.x,p.y,0.f);}
GD int source(unsigned mask,int rank,int n){
    int nsel=__popc(mask);
    if(rank>=n)return -1;
    return rank<nsel?atRank(mask,rank):atRank(((1u<<n)-1)&~mask,rank-nsel);
}
// Each lane measures one local patch in one view. Offset and contrast
// are eliminated independently per patch. The inverse-depth plane and
// its normal equations are common to the entire leaf.
GD float observe(Geometry g,const Job& job,Field seed,Element leaf,Plan plan,
                 float width,float cx,float cy,float step,int phase,alignment::Linear& terms){
    int lane=threadIdx.x&31;
    auto& row=g.nodes[job.reference];
    // Maintain quadrant alignment for short lists. Missing lanes carry no
    // observation. The rigid and variable cases use the same layout.
    int views=plan.views>=4?plan.views:min(plan.views,row.lens.count);
    if(!views)return 0;
    int slot=source(leaf.mask,lane%views,row.lens.count);
    if(slot<0||slot>=row.lens.count)return 0;
    const auto& link=row.link[slot];
    // Evenly distribute samples over the patch. Transpose the pattern in
    // alternating sweeps. A different number of views leaves the warp full.
    int j=lane/views,n=(31-lane%views)/views+1;
    int w=n>=16?4:n>=8?4:2,h=(n+w-1)/w;
    float a=((j%w+.5f)/w-.5f)*2.f,b=((j/w+.5f)/h-.5f)*2.f;
    float dx=(phase&1?b:a)*width*plan.radius;
    float dy=(phase&1?a:b)*width*plan.radius;
    float x=cx+dx,y=cy+dy;
    Chart p=leaf.p.translate(dx,dy);
    float3 center=link.project(x,y,p.z);
    if(!g.contains(center))return 0;
    float3 u=madd(link.shift,p.x,link.u),v=madd(link.shift,p.y,link.v);
    float3 d=scale3(link.shift,.5f*step);
    float weight=1.f;
    if(plan.strict==2){
        float2 xy=pixel(center);
        int i=clipped(__float2int_rn(xy.x),g.w),k=clipped(__float2int_rn(xy.y),g.h);
        float4 q=move(seed.plane[g.at(link.other,i,k)],xy.x-i,xy.y-k);
        float e=link.roundtrip(x,y,center,q.x)*g.photoScale;
        weight=.12f+.88f/(1.f+.25f*e*e);
    }
    float ref=g.gray(job.reference,x,y),src=g.grayAt(link.other,center);
    alignment::Correlation acc;
    float inv=2.f/width;
    #pragma unroll 1
    for(int j=-2;j<=2;j++){
        #pragma unroll
        for(int i=-2;i<=2;i++){
            float mx=i/g.photoScale,my=j/g.photoScale;
            float r=g.gray(job.reference,x+mx,y+my)-ref;
            float3 h=madd(u,mx,madd(v,my,center));
            if(h.z<=fabsf(d.z))continue;
            float s=g.grayAt(link.other,h)-src;
            float grad=g.grayAt(link.other,madd(d,1.f,h))-g.grayAt(link.other,madd(d,-1.f,h));
            float3 derivative=vec(grad,grad*(dx+mx)*inv,grad*(dy+my)*inv);
            acc.add(r,s,derivative,__expf(-fabsf(r)*(1.f/18.f)));
        }
    }
    float corr=acc.finish(terms,1.f);
    if(!(corr>.28f))return 0;
    if(plan.strict==1){
        int u=clipped(__float2int_rn(x),g.w),v=clipped(__float2int_rn(y),g.h);
        float4 prior=move(seed.plane[g.at(job.reference,u,v)],x-u,y-v);
        float err=(prior.x-p.z)/step;
        float k=(.03f+.12f*terms.H.trace())/(1.f+err*err);
        terms.observation(vec(1,dx*inv,dy*inv),err,k);
    }
    return weight*sqr(clampf((corr-.28f)/.58f,0.f,1.f));
}
__global__ void refine(Geometry g,Layout t,Field seed,const Job* jobs,int count,Plan plan,int phase){
    int id=(blockIdx.x*blockDim.x+threadIdx.x)>>5;
    if(id>=count)return;
    int lane=threadIdx.x&31;
    auto job=jobs[id];auto model=t.node[job.index];
    float width=float(1<<job.level);
    float cx=job.x+.5f*(width-1.f),cy=job.y+.5f*(width-1.f);
    const auto& row=g.nodes[job.reference];
    float scale=g.photoScale*sensitivity(row,cx,cy,model.p.z);
    if(!(scale*model.p.z>4))return;
    float step=fminf(.02f*model.p.z,1.f/scale);
    alignment::Linear a;
    float w=observe(g,job,seed,model,plan,width,cx,cy,step,phase,a);
    if(!(w>0)){a=alignment::Linear{};w=0;}
    float mass=add(w);
    alignment::Linear b;
    b.g.x=add(w*a.g.x);b.g.y=add(w*a.g.y);b.g.z=add(w*a.g.z);
    b.H.xx=add(w*a.H.xx);b.H.yy=add(w*a.H.yy);b.H.zz=add(w*a.H.zz);
    b.H.xy=add(w*a.H.xy);b.H.xz=add(w*a.H.xz);b.H.yz=add(w*a.H.yz);
    if(!lane && mass>.25f) {
        float3 v;
        if(!b.H.solve(b.g,v,.002f*mass+.008f*b.H.trace()))return;
        float amount=plan.step*step/fmaxf(1.f,fabsf(v.x)+fabsf(v.y)+fabsf(v.z));
        Chart p=model.p;
        p.z+=amount*v.x;p.x+=amount*v.y*2.f/width;p.y+=amount*v.z*2.f/width;
        if(acceptable(p,row.lens,width))t.node[job.index].p=p;
    }
}
// Group by four quadrants. Eight lanes on a quadrant see either two
// patches times four cameras, or one patch times eight cameras. Plane-only
// and relief experiments use exactly the same photometric samples.
GD float subtotal(float value,float w){
    value*=w;
    for(int j=4;j;j>>=1)value+=__shfl_down_sync(0xffffffffu,value,j,8);
    return (threadIdx.x&7)==0?value:0.f;
}
__global__ void marginal(Geometry g,Layout t,Field seed,const Job* jobs,int count,Plan plan,
                         int phase,float* offsets){
    int id=(blockIdx.x*blockDim.x+threadIdx.x)>>5;
    if(id>=count)return;
    int lane=threadIdx.x&31;
    auto job=jobs[id];auto model=t.node[job.index];
    float width=float(1<<job.level);
    float cx=job.x+.5f*(width-1.f),cy=job.y+.5f*(width-1.f);
    const auto& row=g.nodes[job.reference];
    float scale=g.photoScale*sensitivity(row,cx,cy,model.p.z);
    if(!(scale*model.p.z>4))return;
    float step=fminf(.02f*model.p.z,1.f/scale);
    alignment::Linear a;
    float w=observe(g,job,seed,model,plan,width,cx,cy,step,phase,a);
    if(!(w>0)){a=alignment::Linear{};w=0;}
    float mass=add(w);
    alignment::Linear block;
    block.g.x=subtotal(a.g.x,w);block.g.y=subtotal(a.g.y,w);block.g.z=subtotal(a.g.z,w);
    block.H.xx=subtotal(a.H.xx,w);block.H.yy=subtotal(a.H.yy,w);block.H.zz=subtotal(a.H.zz,w);
    block.H.xy=subtotal(a.H.xy,w);block.H.xz=subtotal(a.H.xz,w);block.H.yz=subtotal(a.H.yz,w);
    auto e=quadrant_bias::form(block,quadrant_bias::parallel(model.p,.5f*width),plan.prior);
    // Limit relief to intrinsically multi-site regions. A one-knot pilot
    // can only have distinct quadrant values if the readout grid splits.
    bool vary=job.level>0||plan.subdivide;
    if(vary && plan.relief!=3)e.eliminate(block);
    alignment::Linear b;
    b.g.x=add(block.g.x);b.g.y=add(block.g.y);b.g.z=add(block.g.z);
    b.H.xx=add(block.H.xx);b.H.yy=add(block.H.yy);b.H.zz=add(block.H.zz);
    b.H.xy=add(block.H.xy);b.H.xz=add(block.H.xz);b.H.yz=add(block.H.yz);
    float3 shift{};float accepted=0;
    if(!lane && mass>.25f){
        float3 v;
        if(b.H.solve(b.g,v,.002f*mass+.008f*b.H.trace())){
            float factor=plan.step/fmaxf(1.f,fabsf(v.x)+fabsf(v.y)+fabsf(v.z));
            Chart p=model.p;
            p.z+=factor*step*v.x;p.x+=factor*step*v.y*2.f/width;p.y+=factor*step*v.z*2.f/width;
            if(acceptable(p,row.lens,width)){
                t.node[job.index].p=p;shift=scale3(v,factor);accepted=1;
            }
        }
    }
    if(!offsets || !vary)return;
    shift.x=__shfl_sync(0xffffffffu,shift.x,0);
    shift.y=__shfl_sync(0xffffffffu,shift.y,0);
    shift.z=__shfl_sync(0xffffffffu,shift.z,0);
    accepted=__shfl_sync(0xffffffffu,accepted,0);
    if(!(lane&7)){
        int k=quadrant_bias::quadrant(lane>>3,phase);
        float unit=step/(model.p.z+shift.x*step);
        float reliefShift=clampf(e.optimum(shift),-1.f,1.f)*plan.step;
        offsets[4*job.index+k]=accepted*unit*reliefShift;
    }
}
__global__ void sample(Geometry g,Geometry outGrid,Layout t,const int* owner,Plan plan,Field seed,
                       Field out,const float* offsets){
    auto r=threadRay(outGrid);
    if(!outGrid.in(r.x,r.y))return;
    int scale=1<<plan.subdivide;
    int i=g.at(r.ref,r.x>>plan.subdivide,r.y>>plan.subdivide);
    int k=owner[i],d=0;
    for(int j=1;j<=plan.depth;j++)if(k>=t.base[j])d=j;
    int width=scale<<d;
    int x=r.x&(width-1),y=r.y&(width-1);
    float half=.5f*(width-1);
    Chart p=t.node[k].p.translate((x-half)/scale,(y-half)/scale);
    p.x/=scale;p.y/=scale;
    if(offsets && width>1){
        auto shifted=quadrant_bias::scaled(p,1.f+offsets[4*k+quadrant_bias::slot(x,y,width)]);
        if(acceptable(shifted,outGrid.nodes[r.ref].lens,1))p=shifted;
    }
    // Subdivision evaluates beyond pilot centers by a quarter step.
    if(!acceptable(p,outGrid.nodes[r.ref].lens,1)){
        auto q=seed.plane[i];
        p={q.x,q.y/scale,q.z/scale};
    }
    out.set(r.id(),make_float4(p.z,p.x,p.y,seed.plane[i].w),seed.views[i],seed.quality[i]);
}
__global__ void scatter(Geometry g,Layout t,const int* owner,int depth,Field seed,Field out){
    auto r=threadRay(g);
    if(!g.in(r.x,r.y))return;
    int i=r.id();
    int k=owner[i],d=0;
    for(int j=1;j<=depth;j++)if(k>=t.base[j])d=j;
    float half=.5f*((1<<d)-1);
    auto p=t.node[k].p.translate(float(r.x&((1<<d)-1))-half,float(r.y&((1<<d)-1))-half);
    out.set(i,make_float4(p.z,p.x,p.y,seed.plane[i].w),seed.views[i],seed.quality[i]);
}
void solve(const std::vector<std::unique_ptr<Level>>& pyramid,Geometry grid,
           FieldData& current,FieldData& next,Settings s,Runtime& time){
    Plan plan=s.tree;
    Layout t(grid,plan.depth);
    Buffer<Element> nodes(t.count);t.node=nodes.get();
    Buffer<int> owner(grid.size()),counters(7);
    Buffer<Job> jobs(grid.size());
    counters.fill();
    dim3 block(32,4);
    initial<<<grid.blocks(),block>>>(grid,current.get(),t);
    CUDA(cudaGetLastError());
    for(int d=1;d<=plan.depth;d++){
        dim3 shape(up(t.width[d],32),up(t.height[d],4),grid.m);
        combine<<<shape,block>>>(grid,t,plan,d);
        CUDA(cudaGetLastError());
    }
    select<<<grid.blocks(),block>>>(grid,t,plan.depth,owner.get(),jobs.get(),counters.get());
    CUDA(cudaGetLastError());
    int count[7];counters.read(count);
    int patches=0;
    std::cout<<"tangent tree proposals "<<grid.size()<<" optimized "<<count[0]<<" leaves";
    for(int j=0;j<=plan.depth;j++){
        std::cout<<" "<<count[j+1];patches+=count[j+1]*(1<<(2*j));
    }
    std::cout<<std::endl;
    if(!count[0]||patches!=grid.size())throw std::runtime_error("invalid leaf coverage");
    time.mark("partition",grid.step);
    Buffer<float> offsets(plan.relief>=2?4*size_t(t.count):0);
    if(offsets.size())offsets.fill();
    int phase=0;
    for(int d=plan.start;d>=0;d--){
        Geometry view=grid;
        auto rates=resolution::rates(grid.step,d,s.imageFloor);
        view.image=pyramid[rates.image]->g.image;
        view.photoScale=rates.virtualScale;view.fetchScale=rates.fetch;
        for(int i=0;i<plan.iterations;i++){
            if(plan.relief){
                float* write=(d==0 && i+1==plan.iterations)?offsets.get():nullptr;
                marginal<<<up(count[0],4),128>>>(view,t,current.get(),jobs.get(),count[0],plan,phase++,write);
            }else refine<<<up(count[0],4),128>>>(view,t,current.get(),jobs.get(),count[0],plan,phase++);
            CUDA(cudaGetLastError());
        }
        time.mark("treephoto",d);
    }
    auto output=pyramid[grid.step-plan.subdivide]->g;
    if(plan.subdivide)next=FieldData(output.size());
    if(plan.subdivide || offsets.size()){
        sample<<<output.blocks(),block>>>(grid,output,t,owner.get(),plan,current.get(),next.get(),offsets.get());
    }else scatter<<<grid.blocks(),block>>>(grid,t,owner.get(),plan.depth,current.get(),next.get());
    CUDA(cudaGetLastError());
    std::swap(current,next);
    if(s.verify)diagnostics(output,current,s,"");
    time.mark("treeread",grid.step);
}
}
