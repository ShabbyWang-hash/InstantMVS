// Included inside idpe::charts. Read the same coarse sites for all three
// policies, independently of how many other sites the solver evaluated.
namespace mixed {
using updates::Domain;
#include "update_priority.inc"
__global__ void combine(Domain d,Maps q,Maps h,Maps out,Camera old,Camera fine){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=d.qw*d.qh)return;
    int x=i%d.qw,y=i/d.qw;
    float4 value=q.plane[i];
    unsigned views=q.views[i];
    if(d.chosen(x,y)){
        int j=d.child(x,y);
        value=h.plane[j];
        float4 n=TransformNormal2RefCam(fine,value);
        float u=(x-old.K[2])/old.K[0],v=(y-old.K[5])/old.K[4];
        float a=(j%d.w-fine.K[2])/fine.K[0],b=(j/d.w-fine.K[5])/fine.K[4];
        float depth=lattice::transport(value.w,n.x,n.y,n.z,a,b,u,v);
        if(depth>=old.depth_min*.6f && depth<=old.depth_max*1.2f){
            value.w=depth;
            views=h.views[j];
        }else{
            value=make_float4(0,0,0,0);
            views=0;
        }
    }
    out.plane[i]=value;
    out.views[i]=views;
    out.state[i]=q.state[i];
}
struct Experiment {
    std::vector<MapOwner> old;
    std::vector<Camera> calib;
    MapOwner backup;
    Buffer<uchar> chosen;
    Buffer<unsigned> selected;
    int live=0;
    void initialize(const std::vector<Camera>& input,int size){
        if(!updates::plan.enabled())return;
        old.resize(input.size());
        calib=input;
        chosen.reset(size);selected.reset(1);selected.fill();
        backup=MapOwner(size);
        live=size;
    }
    Domain domain(int ref,Camera now)const{
        auto c=calib[ref];
        return {c.width,c.height,now.width,now.height,updates::plan.quota,updates::plan.pattern,ref};
    }
    void before(int ref,Camera now,Maps current){
        if(!live)return;
        Domain d=domain(ref,now);
        updates::snapshot<<<(live+255)/256,256>>>(d,current,backup.get(),chosen.get(),selected.get());
        if(updates::plan.policy==1)updates::select(chosen.get());
    }
    void after(int ref,Maps current,Scratch& scratch,Texture* depths){
        if(!live || updates::plan.policy==3)return;
        // Restore outside the update set before any other camera can see
        // this reference's new state. The texture must agree with its map.
        updates::restore<<<(live+255)/256,256>>>(live,current,backup.get(),chosen.get(),scratch.depth.get());
        CUDA(cudaGetLastError());
        depths[ref].set(scratch.depth.get(),cudaMemcpyDeviceToDevice);
    }
    void report(int pass){
        if(!live)return;
        // The counter is read once per pass. Each visited reference
        // contributes exactly one bit per eligible update center.
        unsigned long long total=static_cast<unsigned long long>(live)*old.size();
        unsigned active=selected.scalar();
        selected.fill();
        std::cout<<"update_grid pass "<<pass<<" policy "<<updates::plan.policy
                 <<" quota "<<updates::plan.quota<<" pattern "<<updates::plan.pattern
                 <<" retained "<<active<<" optimized "<<(updates::plan.policy==1?active:total)
                 <<" total "<<total<<std::endl;
    }
    void output(std::vector<MapOwner>& maps,const std::vector<Camera>& last,const std::vector<View>& scene){
        updates::select(nullptr);
        int n=scene[0].cam.width*scene[0].cam.height;
        int m=calib[0].width*calib[0].height;
        MapOwner mixed(m),labels(n);
        for(int i=0;i<int(maps.size());i++){
            MapOwner next(n);
            combine<<<(m+255)/256,256>>>(domain(i,last[i]),old[i].get(),maps[i].get(),mixed.get(),calib[i],last[i]);
            transport<<<(n+255)/256,256>>>(mixed.get(),next.get(),calib[i],scene[i].cam,plan.output);
            if(updates::plan.priority)preferUpdated<<<(n+255)/256,256>>>(domain(i,last[i]),mixed.get(),next.get(),calib[i],scene[i].cam);
            transport<<<(n+255)/256,256>>>(old[i].get(),labels.get(),calib[i],scene[i].cam,plan.output);
            CUDA(cudaGetLastError());
            std::swap(next.state,labels.state);
            maps[i]=std::move(next);
        }
        old.clear();
    }
};
}
