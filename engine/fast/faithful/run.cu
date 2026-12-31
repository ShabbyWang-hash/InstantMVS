// GPU-resident execution of the public ETH3D DPE-MVS schedule.
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <sstream>
#include <future>
#include <omp.h>
#include "common.h"
#ifdef IDPE_CHARTS
#include "chart_plan.h"
#endif
#if defined(IDPE_DIAGNOSTIC) || defined(IDPE_CHARTS)
#include "../lattice/agreement.h"
#endif
#include "pictures.cuh"
#include "../output/prepare.cuh"
#include "scene.h"
#include "bootstrap.h"
#include "textures.cuh"
#include "count.cuh"
#ifdef IDPE_SPARSE_UPDATE
#include "update_mask.cuh"
#endif
#include "core.cuh"
#include "nearest.cuh"
#include "axis.cuh"
#include "window.cuh"
#include "probe.cuh"
#include "cascade.cuh"
#ifdef IDPE_DIAGNOSTIC
#include "probe_test.cuh"
#endif
#include "verify.cuh"
#include "team.cuh"
#include "warp_support.cuh"
#include "panel.cuh"
#include "buckets.cuh"
#include "rows.cuh"
#include "matrix.cuh"
#include "twopatch.cuh"
#include "prune.cuh"
#ifdef IDPE_DIAGNOSTIC
#include "compare.cuh"
#include "reuse.cuh"
#endif

#include "edge_plan.h"
namespace fs=std::filesystem;
namespace idpe {
using Clock=std::chrono::steady_clock;
double since(Clock::time_point t){return std::chrono::duration<double>(Clock::now()-t).count();}
// Use the release's cross-axis ratios, even for odd extents. The source
// continues without writing out-of-range destinations. Give them valid/clamped
// values here to avoid the allocator residue becoming a scene prior.
__global__ void upsample(Maps old,Maps now,int ow,int oh,int w,int h) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=w*h) return;
    float sx=float(w)/ow,sy=float(h)/oh;
    int x=min(ow-1,int((i%w)/sy)), y=min(oh-1,int((i/w)/sx));
    int j=y*ow+x;
    now.plane[i]=old.plane[j];now.views[i]=old.views[j];now.state[i]=old.state[j];
}
__global__ void setupVisit(int n,int* id,uchar* state,bool apd) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n) { id[i]=i; if(!apd) state[i]=STRONG; }
}
__global__ void finalize(int n,Maps m,float* depth,float zmin,float zmax) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n) return;
    float z=m.plane[i].w;
    if(!(z>=zmin && z<=zmax)) {
        m.state[i]=UNKNOWN;
        z=m.plane[i].w=0;
    }
    depth[i]=z;
}

struct Stopwatch {
    bool enabled=false;
    std::map<std::string,double> times;
    Clock::time_point last;
    void begin(){if(enabled){ CUDA(cudaDeviceSynchronize());last=Clock::now(); }}
    void mark(const char *name){
        if(enabled) { CUDA(cudaDeviceSynchronize()); times[name]+=since(last);last=Clock::now(); }
    }
    void print(int level,int view,int pass) {
        if(!enabled)return;
        std::cout<<"profile "<<level<<" "<<view<<" "<<pass<<std::fixed<<std::setprecision(6);
        for(const auto& t:times) std::cout<<" "<<t.first<<"="<<t.second;
        std::cout<<std::endl;
    }
};
struct Scratch {
    Buffer<curandState> rand;
    Buffer<float> cost,depth,complex;
    Buffer<float4> fit;
    Buffer<unsigned> pendingViews;
    Buffer<uchar> edge,low,reliable,weights;
    Buffer<int> labels,id,radius;
    Buffer<short2> nearest,neighbours,boundary,rays;
    Buffer<PatchMatchParams> params{1};
    Buffer<cudaTextureObjects> image_tex{1},depth_tex{1};
    Buffer<Camera> cams{MAX_IMAGES};
    Buffer<DataPassHelper> helper{1};
    Scratch(size_t n,size_t nlow):rand(n),cost(n),depth(n),complex(n),fit(n),pendingViews(n),edge(n),low(nlow),
        reliable(n),weights(n*MAX_IMAGES),labels(n),id(n),radius(n),nearest(n),
        neighbours(n*NEIGHBOUR_NUM),boundary(n*8),rays(n*8){}
    DataPassHelper configure(int w,int h,int lw,int lh,int index,Maps m,unsigned long long seed) {
        DataPassHelper d{};
        d.width=w; d.height=h; d.low_width=lw; d.low_height=lh;
        d.ref_index=index; d.seed=seed;
        d.texture_objects_cuda=image_tex.get();d.texture_depths_cuda=depth_tex.get();
        d.cameras_cuda=cams.get();d.plane_hypotheses_cuda=m.plane;d.rand_states_cuda=rand.get();
        d.selected_views_cuda=m.views;d.neighbours_cuda=neighbours.get();d.neighbours_map_cuda=id.get();
        d.weak_info_cuda=m.state;d.costs_cuda=cost.get();d.params=params.get();
        d.fit_plane_hypotheses_cuda=fit.get();d.label_cuda=labels.get();
        d.label_boundary_cuda=boundary.get();d.weak_reliable_cuda=reliable.get();
        d.view_weight_cuda=weights.get();d.weak_nearest_strong=nearest.get();d.edge_cuda=edge.get();
        d.edge_low_res_cuda=low.get();d.edge_neigh_cuda=rays.get();
        d.complex_cuda=complex.get();d.radius_cuda=radius.get();
        return d;
    }
};
struct Scale {
    int level=0,div=1,w=0,h=0;
    std::vector<cv::Mat> img,edges,label;
    std::vector<Camera> cams;
    double cpu=0;
    explicit Scale(int m):img(m),edges(m),label(m),cams(m){}
};
std::unique_ptr<Scale> prepare(const std::vector<View>& scene,const std::vector<cv::Mat>& gray,
                               std::vector<EdgePlan>& plans,int level,int last,int threads) {
    auto t=Clock::now();
    int m=scene.size(),div=1<<level;
    auto out=std::make_unique<Scale>(m);
    int w=std::round(float(gray.front().cols)/div);
    int h=std::round(float(gray.front().rows)/div);
    out->level=level; out->div=div; out->w=w; out->h=h;
    #pragma omp parallel for num_threads(threads) schedule(dynamic)
    for(int i=0;i<m;i++) {
        Camera cam=scene[i].cam;
        float sx=float(w)/cam.width,sy=float(h)/cam.height;
        cam.K[0]*=sx;cam.K[2]*=sx;cam.K[4]*=sy;cam.K[5]*=sy;
        cam.width=w;cam.height=h;out->cams[i]=cam;
        cv::Mat f,bytes;
        gray[i].convertTo(f,CV_32F);
        if(div==1) out->img[i]=f;
        else cv::resize(f,out->img[i],cv::Size(w,h),0,0,cv::INTER_LINEAR);
        out->img[i].convertTo(bytes,CV_8U);
        out->edges[i]=fineEdges(bytes);
        // Coarsest labels have no consumer, because use_APD and use_edge are false.
        if(level<last) {
            if(level==last-1) plans[i].initialize(gray[i],last-1);
            out->label[i]=plans[i].labels(level,w,h);
        }
    }
    out->cpu=since(t);
    return out;
}
PatchMatchParams schedule(const Camera& camera,int sources,int step,int maxScale,int div,int pass) {
    PatchMatchParams p{};
    p.max_scale_size=maxScale; p.scale_size=div; p.num_images=sources+1;
    p.depth_min=camera.depth_min*.6f; p.depth_max=camera.depth_max*1.2f;
    p.state=pass?REFINE_ITER:(step?REFINE_INIT:FIRST_INIT);
    p.use_APD=p.use_edge=step>0;
    p.ransac_threshold=.01-step*.00125;
    p.rotate_time=std::min(1<<step,4);
    p.geom_consistency=pass>0;
    p.max_iterations=3;
    p.weak_peak_radius=pass?std::max(6-pass*2,2):6;
    return p;
}

void visit(const Config& cfg, const std::vector<View>& scene, const Scale& scale,
           const std::vector<cv::Mat>& lowest, Texture* images, Texture* depths, cudaTextureObject_t layers,
           std::vector<MapOwner>& state,Scratch& mem,int step,int pass,int ref,int iterations=3) {
    const auto& v=scene[ref];
    int w=scale.w,h=scale.h,n=w*h;
    Maps maps=state[ref].get();
    PatchMatchParams p=schedule(scale.cams[ref],v.src.size(),step,scale.div<<step,scale.div,pass);
    p.max_iterations=iterations;
    const auto& low=lowest[ref];
    auto seed=cfg.seed ? cfg.seed+0x9e3779b97f4a7c15ULL*((4ull*step+pass)*scene.size()+ref) : 0;
    auto d=mem.configure(w,h,low.cols,low.rows,v.id,maps,seed);
    d.layered=layers;
    d.next_costs=mem.depth.get();
    d.next_views=mem.pendingViews.get();
    cudaTextureObjects tex{},ztex{};
    Camera c[MAX_IMAGES]{};
    for(int j=0;j<p.num_images;j++){
        int k=j?v.src[j-1]:ref;
        d.layer_indices[j]=cfg.byteLayers && layers && scale.div==1?~k:k;
        c[j]=scale.cams[k];
        tex.images[j]=images[k].tex; ztex.images[j]=depths[k].tex;
    }
#ifdef IDPE_COUNT
    audit::reset();
#endif
    Stopwatch timer; timer.enabled=cfg.profile;timer.begin();
    mem.cams.upload(c);mem.image_tex.upload(&tex);mem.depth_tex.upload(&ztex);
    mem.params.upload(&p);mem.helper.upload(&d);
    DataPassHelper* info=mem.helper.get();
    if(step) {
        mem.edge.upload(scale.edges[ref].data);
        mem.low.upload(low.data);
        if(scale.label[ref].empty()) throw std::runtime_error("missing support label");
        mem.labels.upload(scale.label[ref].ptr<int>());
    }
    dim3 fb(16,16),fg((w+15)/16,(h+15)/16);
    dim3 hb(32,16),hg((w+31)/32,(h+31)/32);
    setupVisit<<<(n+255)/256,256>>>(n,mem.id.get(),maps.state,p.use_APD);
    cacheWarps<<<1,32>>>(info);
    timer.mark("setup");
    if(cfg.streams)initStreams<<<(n+255)/256,256>>>(info);
    else InitRandomStates<<<fg,fb>>>(info);
    timer.mark("rng");
    if(step){
        if(cfg.axis && axis::canUse(w,h))axis::indexed(d,info,mem.fit.get());
        else GenEdgeInform<<<fg,fb>>>(info);
        timer.mark("rays");
        nearestByIntegral(maps.state,mem.nearest.get(),reinterpret_cast<int*>(mem.fit.get()),w,h);
        timer.mark("nearest");
        if(cfg.cooperative){
#ifdef IDPE_TRIAL_DEBUG
            if(cfg.parallelMin)trial_diagnostic::reset();
#endif
            if(cfg.parallelMin){
                auto map=fence::create(d,mem.fit.get(),std::max(1,cfg.fence));
                if(p.rotate_time==2)groupNeighbours<2,true,4,false,true><<<(n+3)/4,dim3(32,4)>>>(info,map,nullptr,0,0,cfg.parallelMin);
                else groupNeighbours<4,true,4,false,true><<<(n+3)/4,dim3(32,4)>>>(info,map,nullptr,0,0,cfg.parallelMin);
            }else if(cfg.panel && p.rotate_time==4 && n>=4){
                auto map=fence::create(d,mem.fit.get(),std::max(1,cfg.fence));
                panel::generate(d,info,map,reinterpret_cast<short2*>(mem.weights.get()),cfg.verify,cfg.rayTeam);
            }else if(cfg.fence){
                auto map=fence::create(d,mem.fit.get(),cfg.fence);
                if(p.rotate_time==2)groupNeighbours<2,true><<<(n+3)/4,dim3(32,4)>>>(info,map);
                else groupNeighbours<4,true><<<(n+3)/4,dim3(32,4)>>>(info,map);
            }
            else if(p.rotate_time==2)groupNeighbours<2><<<(n+3)/4,dim3(32,4)>>>(info);
            else groupNeighbours<4><<<(n+3)/4,dim3(32,4)>>>(info);
        } else compactNeighbours<<<fg,fb>>>(info);
        timer.mark("neighbours");
#ifdef IDPE_TRIAL_DEBUG
        if(cfg.parallelMin)trial_diagnostic::report();
#endif
        NeigbourUpdate<<<fg,fb>>>(info);
        timer.mark("label");
    }
    RandomInitialization<<<fg,fb>>>(info);
    timer.mark("initial");
#ifdef IDPE_DIAGNOSTIC
    reuse::Probe stats;
#endif
    for(int i=0;i<p.max_iterations;i++){
#ifdef IDPE_DIAGNOSTIC
        if(!i && cfg.compare>0){differential::compete<false>(d,mem.helper,p.num_images-1,i,cfg.compare);timer.begin();}
#endif
        if(cfg.team && (step || cfg.coarseTeam)) {
            dispatch<false>(w*((h+1)/2),i,0,p.num_images-1,info,cfg.matrix,cfg.rows,cfg.expandRows,cfg.buckets,cfg.packed);
            dispatch<false>(w*((h+1)/2),i,1,p.num_images-1,info,cfg.matrix,cfg.rows,cfg.expandRows,cfg.buckets,cfg.packed);
        } else {
            BlackPixelUpdateStrong<<<hg,hb>>>(i,info);
            RedPixelUpdateStrong<<<hg,hb>>>(i,info);
        }
        timer.mark("strong");
        if(step){
            RANSACToGetFitPlane<<<fg,fb>>>(info);
            timer.mark("fit");
#ifdef IDPE_DIAGNOSTIC
            if(cfg.reuseProbe){stats.record(d,info,i);timer.begin();}
            if(!i && cfg.compare>0){differential::compete<true>(d,mem.helper,p.num_images-1,i,cfg.compare);timer.begin();}
#endif
            if(cfg.twin && p.num_images<=17)pruneWeak<true><<<(n+127)/128,128>>>(i,info);
            else if(cfg.pruneWeak && p.num_images<=17)pruneWeak<false><<<(n+127)/128,128>>>(i,info);
            else if(cfg.team && !cfg.plainWeak) dispatch<true>(n,i,0,p.num_images-1,info,cfg.matrix,cfg.rows,cfg.expandRows,cfg.buckets,cfg.packed);
            else {
                BlackPixelUpdateWeak<<<hg,hb>>>(i,info);
                RedPixelUpdateWeak<<<hg,hb>>>(i,info);
            }
            timer.mark("weak");
        }
    }
    if(cfg.verify) verifySimilarity(info,n);
    GetDepthandNormal<<<fg,fb>>>(info);
    BlackPixelFilterStrong<<<hg,hb>>>(info);
    RedPixelFilterStrong<<<hg,hb>>>(info);
    timer.mark("filter");
#ifdef IDPE_DIAGNOSTIC
    if(cfg.compareProbe){cascade::measure(d,n,cfg.compareProbe);timer.begin();}
#endif
    if(cfg.verify) verifyProbes(info,d,n,cfg.halfProbe,cfg.cascade);
    else if(cfg.scalar) {
        DepthToWeak<<<fg,fb>>>(info);
        timer.mark("disparity");
        LocalRefine<<<fg,fb>>>(info);
        timer.mark("local");
    } else {
        cascade::launch(info,n,cfg.cascade,cfg.halfProbe);
        timer.mark("probe");
    }
    finalize<<<(n+255)/256,256>>>(n,maps,mem.depth.get(),p.depth_min,p.depth_max);
    CUDA(cudaGetLastError());
    depths[ref].set(mem.depth.get(),cudaMemcpyDeviceToDevice);
    timer.mark("commit");
    timer.print(step,v.id,pass);
#ifdef IDPE_COUNT
    audit::report();
#endif
}
#ifdef IDPE_DIAGNOSTIC
#include "replay.cuh"
#include "lattice.inc"
#endif
#ifdef IDPE_CHARTS
#include "charts.inc"
#endif
#ifdef IDPE_BOOTSTRAP
#include "seed.cuh"
} // namespace idpe
#else
void run(const fs::path& root, Config cfg) {
    const auto t0=Clock::now();
    auto scene=loadViews(root);
    int m=scene.size();
    auto out=root/"DPE"/"DPE.ply";
    if(fs::exists(out)) throw std::runtime_error("refusing to overwrite "+out.string());
    fs::create_directories(out.parent_path());
    cv::setNumThreads(1);
    std::vector<cv::Mat> gray(m);
    pictures::Pictures decoded;
    if(cfg.gpuJpeg) {
        std::vector<std::string> files;
        for(const auto& v:scene)files.push_back(v.jpeg);
        decoded=pictures::read(files,cfg.threads);
        cfg.decoded=&decoded;
        for(int i=0;i<m;i++){
            gray[i].create(decoded.h,decoded.w,CV_8U);
            CUDA(cudaMemcpy(gray[i].data,decoded[i].y,size_t(decoded.w)*decoded.h,cudaMemcpyDeviceToHost));
        }
    }else{
        auto io=std::async(std::launch::async,[&](){
            #pragma omp parallel for schedule(dynamic) num_threads(cfg.threads)
            for(int i=0;i<m;i++) gray[i]=cv::imread(scene[i].jpeg,cv::IMREAD_GRAYSCALE);
        });
        CUDA(cudaSetDevice(0));
        io.get();
    }
    int w=gray.front().cols,h=gray.front().rows;
    if(w<16 || h<16 || w>32767 || h>32767 || size_t(w)*h>INT_MAX/MAX_IMAGES)
        throw std::runtime_error("image extent outside DPE limits");
    for(int i=0;i<m;i++){
        if(gray[i].cols!=w||gray[i].rows!=h) throw std::runtime_error("missing or inconsistent grayscale image: "+scene[i].jpeg);
        scene[i].cam.width=w;scene[i].cam.height=h;
    }
#ifdef IDPE_CHARTS
    if(!charts::plan.levels.empty()){
        std::cout<<"InstantDPE "<<m<<" views, "<<w<<" x "<<h<<" chart levels "<<charts::plan.levels.size()
                 <<" init_s "<<since(t0)<<std::endl;
        return charts::solve(scene,gray,cfg,out,t0);
    }
    charts::setUnits(w,h,w,h);
#endif
    int last=0;
    for(int dim=std::max(w,h);dim>800;dim/=2) ++last;
    std::cout<<"InstantDPE "<<m<<" views, "<<w<<" x "<<h<<" scales "<<last+1
             <<" init_s "<<since(t0)<<std::endl;
#ifdef IDPE_DIAGNOSTIC
    if(!cfg.mapsIn.empty()){
        if(!cfg.mapsOut.empty() || !cfg.replay.empty() || !cfg.capture.empty())
            throw std::runtime_error("incompatible replay options");
        std::vector<MapOwner> restored(m);
        diagnostic::fields(cfg.mapsIn,scene,restored,false);
        diagnostic::lattice_test::apply(scene,restored);
        fuse(scene,restored,out.string(),cfg);
        return;
    }
    if(!cfg.replay.empty())return diagnostic::replay(cfg,scene,gray,last);
#endif
    cloud::Preparation output(out.string(),size_t(w)*h*m,cfg.writer,cfg.threads);
    int ow=0,oh=0;
    std::vector<MapOwner> maps(m);
    std::vector<cv::Mat> lowest;
    std::vector<EdgePlan> plans(m);
    std::future<std::unique_ptr<Scale>> pending;
    auto startLevel=[&](int level){
        return std::async(std::launch::async,[&,level]{return prepare(scene,gray,plans,level,last,cfg.threads);});
    };
    Window overflow(cfg.resident,m);
    pending=startLevel(last);
    for(int step=0;step<=last;step++) {
        const auto ts=Clock::now();
        auto scale=pending.get();
        if(!step)lowest=scale->edges;
        if(step<last) pending=startLevel(last-step-1);
        int sw=scale->w,sh=scale->h,n=sw*sh;
        bool half=cfg.halfImages && step==last;
        bool bytes=cfg.byteLayers && step==last;
        Layers layers;
        if(cfg.team && (step || cfg.coarseTeam) && cfg.layered) layers.create(sw,sh,m,half,bytes);
        std::unique_ptr<Texture[]> images(new Texture[m]),depth(new Texture[m]);
        for(int i=0;i<m;i++){
            images[i].create(sw,sh,half);depth[i].create(sw,sh);
            if(half)gray[i].convertTo(scale->img[i],CV_16F);
            images[i].set(scale->img[i].data,cudaMemcpyHostToDevice);
            if(layers.tex && bytes)layers.loadBytes(i,sw,sh,gray[i].data,gray[i].step);
            else if(layers.tex)layers.load(i,images[i]);
            scale->img[i].release();
            MapOwner cur(n);
            if(step) upsample<<<(n+255)/256,256>>>(maps[i].get(),cur.get(),ow,oh,sw,sh);
            if(step==last && step>0)overflow.arrange(maps,i,std::move(cur));
            else maps[i]=std::move(cur);
        }
        ow=sw;oh=sh;
        Scratch mem(n,lowest.front().total());
        size_t freeB,totalB;
        CUDA(cudaMemGetInfo(&freeB,&totalB));
        std::cout<<"scale "<<step<<" "<<sw<<"x"<<sh<<" prepare_cpu_s "<<scale->cpu
                 <<" wait_and_upload_s "<<since(ts)<<" device_free_MB "<<freeB/1000000<<std::endl;
        for(int pass=0;pass<4;pass++){
#ifdef IDPE_DIAGNOSTIC
            if(!cfg.capture.empty() && step==last && pass==1){
                diagnostic::snapshot(cfg.capture,maps[0],sw,sh,m,depth.get(),true);
                std::cout<<"diagnostic snapshot saved"<<std::endl;
                return;
            }
#endif
            const auto tp=Clock::now();
            for(int ref=0;ref<m;ref++){
                if(step==last && step>0)overflow.fetch(maps,ref);
                visit(cfg,scene,*scale,lowest,images.get(),depth.get(),layers.tex,maps,mem,step,pass,ref);
                if(step==last && step>0)overflow.store(maps,ref);
            }
            CUDA(cudaDeviceSynchronize());
            std::cout<<"pass "<<step<<" "<<pass<<" seconds "<<since(tp)<<std::endl;
        }
        std::cout<<"scale_s "<<step<<" "<<since(ts)<<std::endl;
    }
    gray.clear();lowest.clear();
    if(last>0)overflow.restore(maps);
#ifdef IDPE_DIAGNOSTIC
    if(!cfg.mapsOut.empty())diagnostic::fields(cfg.mapsOut,scene,maps,true);
#endif
    fuse(scene,maps,out.string(),cfg,&output);
    std::cout<<"internal_seconds "<<since(t0)<<std::endl;
}
} // namespace idpe
int main(int argc,char** argv) try {
    using namespace idpe;
    if(argc<2) throw std::runtime_error("usage: instantdpe DENSE_FOLDER [--profile] [--threads N] [--seed N]");
    Config cfg;
    for(int i=2;i<argc;i++){
        std::string key=argv[i];
        if(key=="--profile") cfg.profile=true;
#ifdef IDPE_CHARTS
#ifdef IDPE_SPARSE_UPDATE
        else if(key=="--update-policy" && i+1<argc)updates::plan.policy=std::stoi(argv[++i]);
        else if(key=="--update-quota" && i+1<argc)updates::plan.quota=std::stoi(argv[++i]);
        else if(key=="--update-pattern" && i+1<argc)updates::plan.pattern=std::stoi(argv[++i]);
        else if(key=="--update-priority")updates::plan.priority=true;
#endif
        else if(key=="--chart-schedule" && i+1<argc)charts::plan.parse(argv[++i]);
        else if(key=="--chart-aperture" && i+1<argc)charts::plan.aperture=std::stof(argv[++i]);
        else if(key=="--chart-probe" && i+1<argc)charts::plan.probe=std::stof(argv[++i]);
        else if(key=="--chart-output" && i+1<argc)charts::plan.output=std::stoi(argv[++i]);
        else if(key=="--chart-transfer" && i+1<argc)charts::plan.transfer=std::stoi(argv[++i]);
        else if(key=="--chart-origin")charts::plan.centered=false;
        else if(key=="--chart-area")charts::plan.area=true;
#ifdef IDPE_FEEDBACK
        else if(key=="--chart-feedback" && i+1<argc)charts::plan.feedback=std::stoi(argv[++i]);
        else if(key=="--chart-resolution" && i+1<argc)charts::plan.resolution=std::stof(argv[++i]);
#endif
#endif
        else if(key=="--original-rng")cfg.streams=cfg.cooperative=false;
        else if(key=="--serial-support")cfg.cooperative=false;
#ifdef IDPE_DIAGNOSTIC
        else if(key=="--compare-probes" && i+1<argc)cfg.compareProbe=std::stoi(argv[++i]);
        else if(key=="--reuse")cfg.reuseProbe=true;
        else if(key=="--compare-kernels" && i+1<argc)cfg.compare=std::stoi(argv[++i]);
        else if(key=="--capture" && i+1<argc)cfg.capture=argv[++i];
        else if(key=="--replay" && i+1<argc)cfg.replay=argv[++i];
        else if(key=="--lattice" && i+1<argc)diagnostic::lattice_test::stride=std::stoi(argv[++i]);
        else if(key=="--lattice-rule" && i+1<argc)diagnostic::lattice_test::policy=std::stoi(argv[++i]);
        else if(key=="--maps-in" && i+1<argc)cfg.mapsIn=argv[++i];
        else if(key=="--maps-out" && i+1<argc)cfg.mapsOut=argv[++i];
        else if(key=="--dump" && i+1<argc)cfg.dump=argv[++i];
#endif
        else if(key=="--scalar-coarse") cfg.coarseTeam=false;
        else if(key=="--cascade" && i+1<argc)cfg.cascade=std::stoi(argv[++i]);
        else if(key=="--short-probe")cfg.halfProbe=true;
        else if(key=="--rows")cfg.rows=true;
        else if(key=="--expanded")cfg.expandRows=true;
        else if(key=="--bucket")cfg.buckets=cfg.expandRows=true;
        else if(key=="--parallel-trials" && i+1<argc)cfg.parallelMin=std::stoi(argv[++i]);
        else if(key=="--fence" && i+1<argc)cfg.fence=std::stoi(argv[++i]);
        else if(key=="--axis")cfg.axis=true;
        else if(key=="--ray-team" && i+1<argc)cfg.rayTeam=std::stoi(argv[++i]);
        else if(key=="--panel")cfg.panel=true;
        else if(key=="--packed"&&i+1<argc)cfg.packed=std::stoi(argv[++i]);
        else if(key=="--matrix")cfg.matrix=true;
        else if(key=="--byte-layers")cfg.byteLayers=true;
        else if(key=="--half-images")cfg.halfImages=true;
        else if(key=="--gpu-jpeg")cfg.gpuJpeg=true;
        else if(key=="--fractional" && i+1<argc)cfg.rule.fraction=std::stof(argv[++i]);
        else if(key=="--fuse-normal" && i+1<argc)cfg.rule.normal=std::stof(argv[++i]);
        else if(key=="--fuse-sharpness" && i+1<argc)cfg.rule.sharpness=std::stof(argv[++i]);
        else if(key=="--fuse-depth" && i+1<argc)cfg.rule.combine=std::stof(argv[++i]);
        else if(key=="--sight" && i+1<argc)cfg.sight=std::stoi(argv[++i]);
        else if(key=="--sight-grid" && i+1<argc)cfg.sightGrid=std::stoi(argv[++i]);
        else if(key=="--bound-fusion")cfg.boundFusion=true;
        else if(key=="--prune-fusion")cfg.pruneFusion=true;
        else if(key=="--twin")cfg.twin=true;
        else if(key=="--prune-weak")cfg.pruneWeak=true;
        else if(key=="--plain-weak")cfg.plainWeak=true;
        else if(key=="--plain") cfg.team=false;
        else if(key=="--separate") cfg.layered=false;
        else if(key=="--verify") cfg.verify=true;
        else if(key=="--scalar") cfg.scalar=true;
        else if(key=="--writer"&&i+1<argc) cfg.writer=std::stoi(argv[++i]);
        else if(key=="--resident"&&i+1<argc)cfg.resident=std::stoi(argv[++i]);
        else if(key=="--threads"&&i+1<argc) cfg.threads=std::stoi(argv[++i]);
        else if(key=="--seed"&&i+1<argc) cfg.seed=std::stoull(argv[++i]);
        else throw std::runtime_error("unknown or missing option: "+key);
    }
    if(!cfg.rule.valid(cfg.boundFusion))throw std::runtime_error("invalid fusion settings");
    if(cfg.sight<0 || cfg.sight>8 || cfg.sightGrid<2 || cfg.sightGrid>32)throw std::runtime_error("invalid sight settings");
    if(cfg.byteLayers && (cfg.halfImages || !cfg.layered || !cfg.team))throw std::runtime_error("byte layers require full individual textures and cooperative layered matching");
    if(cfg.cascade<0 || cfg.cascade>8 || (cfg.cascade && (cfg.scalar || cfg.halfProbe)))throw std::runtime_error("choose a single probe mode in 0..8");
    if(cfg.compareProbe && (cfg.replay.empty() || cfg.compareProbe<1 || cfg.compareProbe>15 || !(cfg.compareProbe&1)))throw std::runtime_error("probe comparison requires replay with 1..15 odd repetitions");
    if(cfg.packed<0 || cfg.packed>23)throw std::runtime_error("expected --packed 0..23");
    if(cfg.rayTeam<0 || cfg.rayTeam>8 || (cfg.rayTeam && !cfg.panel))throw std::runtime_error("choose a panel ray team threshold in 0..8");
    if(cfg.parallelMin<0 || cfg.parallelMin>32 || (cfg.parallelMin && (!cfg.cooperative || cfg.panel)))throw std::runtime_error("expected --parallel-trials 0..32 and cooperative non-panel execution");
    if(cfg.fence<0 || cfg.fence>2)throw std::runtime_error("expected --fence 0..2");
    if(cfg.writer<0 || cfg.writer>6)throw std::runtime_error("expected --writer 0..6");
    if(cfg.resident<0)throw std::runtime_error("expected --resident >=0");
    if(cfg.threads<1 || cfg.threads>128) throw std::runtime_error("choose 1..128 CPU threads");
    if(cfg.compare && (cfg.replay.empty() || cfg.compare<1 || cfg.compare>15 || !(cfg.compare&1)))
        throw std::runtime_error("Kernel comparison requires --replay and an odd repeat count in 1..15");
#ifdef IDPE_SPARSE_UPDATE
    updates::plan.check();
    if(updates::plan.enabled()){
        const auto& p=charts::plan;
        if(p.levels.size()<2||p.centered||p.levels.back().grid>=p.levels[p.levels.size()-2].grid||
           cfg.cascade||cfg.scalar||cfg.halfProbe||!cfg.cooperative||cfg.packed!=3||!cfg.coarseTeam)
           throw std::runtime_error("updates require an origin-aligned chart schedule ending with a finer grid, packed 3 and the standard probe");
    }
#endif
    run(fs::path(argv[1]),cfg);
    return 0;
} catch(const std::exception& e) {
    std::cerr<<"ERROR "<<e.what()<<"\n";
    return 1;
}

#endif // IDPE_BOOTSTRAP
