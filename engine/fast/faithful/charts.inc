// Included inside namespace idpe. Full DPE decisions on chart sites followed
// by native projection, depth/normal consistency and ordered color fusion.
namespace charts {
Camera adapted(Camera c,const Calibration& r){
    c.width=r.width;c.height=r.height;
    c.K[0]*=r.kx;c.K[4]*=r.ky;
    c.K[2]=c.K[2]*r.kx+r.cx;c.K[5]=c.K[5]*r.ky+r.cy;
    return c;
}
std::unique_ptr<Scale> prepareCharts(const std::vector<View>& scene,const std::vector<cv::Mat>& gray,
             std::vector<EdgePlan>& plans,int step,int threads){
    auto t=Clock::now();
    Level l=plan.levels[step];
    const int n=scene.size();
    auto out=std::make_unique<Scale>(n);
    Calibration g(gray[0].cols,gray[0].rows,l.grid,plan.centered);
    Calibration p(gray[0].cols,gray[0].rows,l.photo,plan.centered);
    out->w=g.width;out->h=g.height;out->level=l.grid;out->div=1<<l.photo;
    #pragma omp parallel for num_threads(threads) schedule(dynamic)
    for(int i=0;i<n;i++){
        out->cams[i]=adapted(scene[i].cam,g);
        cv::Mat full,ref,bytes;
        gray[i].convertTo(full,CV_32F);
        auto resize=[&](cv::Mat& target,const Calibration& a){
            if(a.width==full.cols && a.height==full.rows)target=full;
            else cv::resize(full,target,{a.width,a.height},0,0,plan.area?cv::INTER_AREA:cv::INTER_LINEAR);
        };
        resize(out->img[i],p);
        if(l.photo==l.grid)ref=out->img[i];else resize(ref,g);
        ref.convertTo(bytes,CV_8U);
        out->edges[i]=fineEdges(bytes);
        if(step){
            if(step==1)plans[i].initialize(gray[i],l.grid);
            out->label[i]=plans[i].labels(l.grid,g.width,g.height);
        }
    }
    out->cpu=since(t);
    return out;
}
// Project each of the four candidate planes onto the new ray before
// selecting a single owner. Preserve the chosen normal, label and view set.
__global__ void transport(Maps src,Maps out,Camera a,Camera b,int mode){
    int id=blockIdx.x*blockDim.x+threadIdx.x;
    if(id>=b.width*b.height)return;
    float u=(id%b.width-b.K[2])/b.K[0],v=(id/b.width-b.K[5])/b.K[4];
    float x=u*a.K[0]+a.K[2],y=v*a.K[4]+a.K[5];
    int ix=__float2int_rd(x),iy=__float2int_rd(y);
    lattice::Depth z[4];
    int index[4];
    #pragma unroll
    for(int k=0;k<4;k++){
        int cx=min(a.width-1,max(0,ix+(k>>1))),cy=min(a.height-1,max(0,iy+(k&1)));
        int j=cy*a.width+cx;
        auto p=src.plane[j],n=TransformNormal2RefCam(a,p);
        float px=(cx-a.K[2])/a.K[0],py=(cy-a.K[5])/a.K[4];
        float d=lattice::transport(p.w,n.x,n.y,n.z,px,py,u,v);
        if(!(d>=b.depth_min*.6f && d<=b.depth_max*1.2f))d=-1.f;
        z[k]={d,(cx-x)*(cx-x)+(cy-y)*(cy-y)};
        index[k]=j;
    }
    int choice=lattice::select(z,mode);
    if(choice<0){
        out.plane[id]=make_float4(0,0,0,0);
        out.state[id]=UNKNOWN;out.views[id]=0;
        return;
    }
    int j=index[choice];
    float4 p=src.plane[j];p.w=z[choice].z;
    out.plane[id]=p;out.state[id]=src.state[j];out.views[id]=src.views[j];
}
#ifdef IDPE_SPARSE_UPDATE
#include "update_output.inc"
#endif
void setUnits(int w,int h,int pw,int ph){
    float a=float(pw)/w,b=float(ph)/h;
    float dx=std::max(plan.aperture,1/a),dy=std::max(plan.aperture,1/b);
    chart_sampling::Units cfg{a,b,dx,dy,1.f+plan.probe*(a-1.f),
        plan.centered?0.f:.5f*(1-a),plan.centered?0.f:.5f*(1-b)};
    CUDA(cudaMemcpyToSymbol(chart_sampling::units,&cfg,sizeof(cfg)));
}
void solve(const std::vector<View>& scene,std::vector<cv::Mat>& gray,const Config& cfg,
           const fs::path& out,Clock::time_point t0){
    int m=scene.size(),width=gray[0].cols,height=gray[0].rows;
    plan.check(width,height);
    if(!cfg.team || !cfg.layered || !cfg.matrix || (cfg.packed!=0 && cfg.packed!=3) || cfg.scalar ||
       cfg.halfImages || cfg.buckets || cfg.pruneWeak || cfg.twin || cfg.rows || cfg.verify || cfg.cascade ||
       cfg.plainWeak || cfg.compare || cfg.compareProbe || cfg.resident)
        throw std::runtime_error("chart path requires default matrix matching or packed mode 3");
    cloud::Preparation output(out.string(),size_t(width)*height*m,cfg.writer,cfg.threads);
    std::vector<MapOwner> maps(m);
    std::vector<EdgePlan> plans(m);
    std::vector<Camera> previous;
#ifdef IDPE_SPARSE_UPDATE
    mixed::Experiment subset;
#endif
    std::vector<cv::Mat> lowest;
    auto start=[&](int step){
        return std::async(std::launch::async,[&,step]{return prepareCharts(scene,gray,plans,step,cfg.threads);});
    };
    auto pending=start(0);
    for(int step=0;step<int(plan.levels.size());step++){
        auto ts=Clock::now();
        auto scale=pending.get();
        auto l=plan.levels[step];
        if(!step)lowest=scale->edges;
        if(step+1<int(plan.levels.size()))pending=start(step+1);
        int w=scale->w,h=scale->h,n=w*h;
        int pw=scale->img[0].cols,ph=scale->img[0].rows;
        setUnits(w,h,pw,ph);
#ifdef IDPE_SPARSE_UPDATE
        if(step+1==int(plan.levels.size()))subset.initialize(previous,n);
#endif
        bool bytes=cfg.byteLayers&&l.photo==0;
        Layers layers;
        layers.create(pw,ph,m,false,bytes);
        auto images=std::make_unique<Texture[]>(m),depths=std::make_unique<Texture[]>(m);
        for(int i=0;i<m;i++){
            images[i].create(pw,ph);depths[i].create(w,h);
            images[i].set(scale->img[i].data,cudaMemcpyHostToDevice);
            if(bytes)layers.loadBytes(i,pw,ph,gray[i].data,gray[i].step);
            else layers.load(i,images[i]);
            scale->img[i].release();
            if(!step)maps[i]=MapOwner(n);
            else if(w!=previous[i].width || h!=previous[i].height){
                MapOwner next(n);
                if(plan.transfer)transport<<<(n+255)/256,256>>>(maps[i].get(),next.get(),previous[i],scale->cams[i],plan.transfer);
                else upsample<<<(n+255)/256,256>>>(maps[i].get(),next.get(),previous[i].width,previous[i].height,w,h);
                CUDA(cudaGetLastError());
#ifdef IDPE_SPARSE_UPDATE
                if(subset.live)subset.old[i]=std::move(maps[i]);
#endif
                maps[i]=std::move(next);
            }
        }
#ifdef IDPE_FEEDBACK
        chart_cycle::Table table{};
        for(int i=0;i<m;i++)table.maps[i]=maps[i].get().plane;
        table.sx=1.f+(float(pw)/w-1.f)*plan.resolution;
        table.sy=1.f+(float(ph)/h-1.f)*plan.resolution;
        table.mode=plan.feedback;
        CUDA(cudaMemcpyToSymbol(chart_cycle::table,&table,sizeof(table)));
#endif
        previous=scale->cams;
        Scratch scratch(n,lowest[0].total());
        std::cout<<"chart "<<step<<" grid "<<w<<"x"<<h<<" image "<<pw<<"x"<<ph
                 <<" variables "<<size_t(n)*m<<" iterations "<<l.iterations
                 <<" prepare_cpu_s "<<scale->cpu<<" wait_and_upload_s "<<since(ts)<<std::endl;
        for(int pass=0;pass<l.passes;pass++){
            auto tp=Clock::now();
            for(int ref=0;ref<m;ref++){
#ifdef IDPE_SPARSE_UPDATE
                subset.before(ref,scale->cams[ref],maps[ref].get());
#endif
                visit(cfg,scene,*scale,lowest,images.get(),depths.get(),layers.tex,maps,scratch,step,pass,ref,l.iterations);
#ifdef IDPE_SPARSE_UPDATE
                subset.after(ref,maps[ref].get(),scratch,depths.get());
#endif
            }
#ifdef IDPE_SPARSE_UPDATE
            subset.report(pass);
#endif
            CUDA(cudaDeviceSynchronize());
            std::cout<<"pass "<<step<<" "<<pass<<" seconds "<<since(tp)<<std::endl;
        }
        std::cout<<"scale_s "<<step<<" "<<since(ts)<<std::endl;
    }
    gray.clear();lowest.clear();
    auto t=Clock::now();
#ifdef IDPE_SPARSE_UPDATE
    if(subset.live)subset.output(maps,previous,scene);
    else
#endif
    if(previous[0].width!=width || previous[0].height!=height){
        int n=width*height;
        for(int i=0;i<m;i++){
            MapOwner next(n);
            transport<<<(n+255)/256,256>>>(maps[i].get(),next.get(),previous[i],scene[i].cam,plan.output);
            CUDA(cudaGetLastError());
            maps[i]=std::move(next);
        }
    }
    CUDA(cudaDeviceSynchronize());
    std::cout<<"native_transport_s "<<since(t)<<std::endl;
    fuse(scene,maps,out.string(),cfg,&output);
    std::cout<<"internal_seconds "<<since(t0)<<std::endl;
}
}
