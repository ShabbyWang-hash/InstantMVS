// Estimate the field on fewer rays while revisiting the original images.
// Coordinates, plane slopes and camera links remain in the knot frame.
// Bilateral samples and photometric displacements have independent units.
namespace knots {
__global__ void reconstruct(Geometry g,Geometry grid,Field in,Field result,int rule){
    Ray r=threadRay(g);
    if(!g.in(r.x,r.y))return;
    float inverse=1.f/(1<<grid.step);
    float x=(r.x+.5f)*inverse-.5f,y=(r.y+.5f)*inverse-.5f;
    int u=__float2int_rd(x),v=__float2int_rd(y);
    float4 emitted[4];
    int source[4];
    lattice::Depth z[4];float4 tangent[4];
    #pragma unroll
    for(int i=0;i<4;i++){
        int j=clipped(u+(i>>1),grid.w),k=clipped(v+(i&1),grid.h);
        int id=grid.at(r.ref,j,k);
        float dx=x-j,dy=y-k;
        float4 t=move(in.plane[id],dx,dy);
        tangent[i]=t;
        t.y*=inverse;t.z*=inverse;
        emitted[i]=t;source[i]=id;
        z[i]={legal(r,t)?1.f/t.x:-1.f,dx*dx+dy*dy};
    }
    int selected=knot_metric::choose(z,tangent,rule);
    if(selected>=0){
        int j=source[selected];
        result.set(r.id(),emitted[selected],in.views[j],in.quality[j]);
    }else{
        int j=grid.at(r.ref,clipped(__float2int_rn(x),grid.w),clipped(__float2int_rn(y),grid.h));
        result.set(r.id(),face(in.plane[j].x),0,0);
    }
}
// Select once per output tile. Only the identity of the plane is shared.
// Native depth, validity, consistency and visibility remain ray specific.
__global__ void assign(Geometry g,Geometry tiles,Geometry grid,Field in,int stride,int rule,int* owner){
    auto u=threadRay(tiles);
    if(!tiles.in(u.x,u.y))return;
    Ray r={g,u.x*stride,u.y*stride,u.ref};
    float x=resolution::grid(resolution::representative(u.x,stride,g.w),grid.step);
    float y=resolution::grid(resolution::representative(u.y,stride,g.h),grid.step);
    int a=__float2int_rd(x),b=__float2int_rd(y);
    float inverse=1.f/(1<<grid.step);
    lattice::Depth z[4];float4 tangent[4];
    int source[4];
    #pragma unroll
    for(int i=0;i<4;i++){
        int j=clipped(a+(i>>1),grid.w),k=clipped(b+(i&1),grid.h);
        float dx=x-j,dy=y-k;
        int id=grid.at(u.ref,j,k);
        float4 p=move(in.plane[id],dx,dy);
        tangent[i]=p;
        p.y*=inverse;p.z*=inverse;
        source[i]=id;
        z[i]={legal(r,p)?1.f/p.x:-1.f,dx*dx+dy*dy};
    }
    int k=knot_metric::choose(z,tangent,rule);
    owner[u.id()]=k<0?-1:source[k];
}
__global__ void extend(Geometry g,Geometry tiles,Geometry grid,Field in,Field out,int stride,const int* owner){
    Ray r=threadRay(g);
    if(!g.in(r.x,r.y))return;
    float inverse=1.f/(1<<grid.step);
    float x=resolution::grid(r.x,grid.step),y=resolution::grid(r.y,grid.step);
    int id=owner[tiles.at(r.ref,r.x/stride,r.y/stride)];
    if(id>=0){
        int offset=id-r.ref*grid.n();
        float4 p=move(in.plane[id],x-offset%grid.w,y-offset/grid.w);
        p.y*=inverse;p.z*=inverse;
        if(legal(r,p)){
            out.set(r.id(),p,in.views[id],in.quality[id]);
            return;
        }
    }
    int j=grid.at(r.ref,clipped(__float2int_rn(x),grid.w),clipped(__float2int_rn(y),grid.h));
    out.set(r.id(),face(in.plane[j].x),0,0);
}
void native(const std::vector<std::unique_ptr<Level>>& pyramid,FieldData& current,FieldData& next,
            Settings s,Runtime& time){
    Geometry grid=pyramid[s.knots]->g;
    if(!next.plane.size())next=FieldData(grid.size());
    if(next.plane.size()!=current.plane.size())throw std::runtime_error("sparse ping-pong shape mismatch");
    Choices choices(grid,s.sources);
    std::cout<<"image floor "<<s.imageFloor<<" read stride "<<s.readStep<<std::endl;
    for(int d=s.knots-1;d>=0;d--){
        if(s.tree.depth && d==s.tree.start){
            plane_tree::solve(pyramid,grid,current,next,s,time);
            break;
        }
        int gap=s.knots-d;
        Geometry view=grid;
        auto rates=resolution::rates(grid.step,d,s.imageFloor);
        view.image=pyramid[rates.image]->g.image;
        view.photoScale=rates.virtualScale;view.fetchScale=rates.fetch;
        int tap=s.knotExtent==0?0:s.knotExtent==1?gap/2:gap;
        view.tapScale=float(1<<tap)/view.photoScale;
        s.seed+=9973u;
        std::cout<<"knot image "<<d<<" grid "<<view.w<<"x"<<view.h<<" magnification "<<view.photoScale
                 <<" taps "<<(1<<tap)<<" rounds "<<s.levels[d]<<std::endl;
        for(int i=0;i<s.levels[d];i++){
            Tiles t=choices.update(view,current.get(),i);
            propagate(view,t,current.get(),next.get(),s,i,true);
            std::swap(current,next);
            time.mark("knotprop",d);
        }
        if(d>=s.weakLevel){
            auto t=choices.update(view,current.get(),0);
            classify(view,t,current.get(),next.get(),s);
            std::swap(current,next);
            time.mark("knotlabel",d);
            if(s.orientationTable)gatherNormals(view,t,current.get(),s,time);
            for(int i=0;i<s.weakRounds;i++){
                if(s.anchor && d>=s.anchorLevel)anchorSearch(view,t,current.get(),next.get(),s,i);
                else weak(view,t,current.get(),next.get(),s,i);
                std::swap(current,next);
                time.mark("knotweak",d);
            }
        }
        if(s.verify)diagnostics(view,current,s,"");
    }
    if(s.tree.subdivide)grid=pyramid[s.knots-1]->g;
    Geometry native=pyramid[0]->g;
    next=FieldData(native.size());
    if(s.readStep==1){
        reconstruct<<<native.blocks(),dim3(32,4)>>>(native,grid,current.get(),next.get(),s.knotRule);
    }else{
        Geometry tiles=native;
        tiles.w=up(native.w,s.readStep);tiles.h=up(native.h,s.readStep);
        Buffer<int> owners(tiles.size());
        assign<<<tiles.blocks(),dim3(32,4)>>>(native,tiles,grid,current.get(),s.readStep,s.knotRule,owners.get());
        CUDA(cudaGetLastError());
        extend<<<native.blocks(),dim3(32,4)>>>(native,tiles,grid,current.get(),next.get(),s.readStep,owners.get());
        CUDA(cudaGetLastError());
    }
    std::swap(current,next);
    next=FieldData();
    time.mark("knotlift",0);
}
}
