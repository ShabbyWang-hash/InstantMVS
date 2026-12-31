// Included inside idpe::adaptive after the general propagation kernel.
// Between launches the selected field is immutable. Every thread writes
// one output position and needs only its own previous label.
namespace refresh {
__global__ void deliver(Geometry g,Field prior,Field fresh,Plan plan){
    Ray r=threadRay(g);
    if(!g.in(r.x,r.y))return;
    Axis col(g.w,plan.spacing,r.ref,0),row(g.h,plan.spacing,r.ref,1);
    int x=col.nearest(r.x),y=row.nearest(r.y),id=r.id(),other=g.at(r.ref,x,y);
    if(other==id){
        prior.set(id,fresh.plane[id],fresh.views[id],fresh.quality[id]);
        return;
    }
    if(!plan.broadcast)return;
    float4 p=move(fresh.plane[other],r.x-x,r.y-y);
    if(legal(r,p))prior.set(id,p,fresh.views[other],prior.quality[id]);
}
template<int Width>
void execute(Geometry g,Tiles t,Field prior,Field fresh,Settings s,int it,bool geometry,Plan plan){
    int step=plan.dense?1:plan.spacing;
    dim3 grid(up(up(g.w,step),32),up(up(g.h,step),4),g.m);
    diffuse<Width,true><<<grid,dim3(32,4)>>>(g,t,prior,fresh,s,it,geometry,step);
}
void revisit(Geometry g,Tiles t,Field prior,Field fresh,Settings s,int it,bool geometry,Plan plan,Runtime& time){
    if(s.profile){
        long long n=0;
        for(int i=0;i<g.m;i++)
            n+=Axis(g.w,plan.spacing,i,0).count()*Axis(g.h,plan.spacing,i,1).count();
        std::cout<<"refresh step "<<plan.spacing<<" retained "<<n<<" evaluated "<<(plan.dense?g.size():n)
                 <<" total "<<g.size()<<" broadcast "<<plan.broadcast<<std::endl;
    }
    if(s.patch==6)execute<6>(g,t,prior,fresh,s,it,geometry,plan);
    else if(s.patch==5)execute<5>(g,t,prior,fresh,s,it,geometry,plan);
    else execute<3>(g,t,prior,fresh,s,it,geometry,plan);
    time.mark("refresh",g.step);
    deliver<<<g.blocks(),dim3(32,4)>>>(g,prior,fresh,plan);
    time.mark("deliver",g.step);
}
}
