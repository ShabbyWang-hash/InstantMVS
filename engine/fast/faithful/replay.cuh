// One native-resolution visit for controlled experiments. Diagnostic builds
// only. Snapshots contain no ground truth and never feed measured solves.
#pragma once
namespace diagnostic {
template<class T> void save(const fs::path& file,const T* ptr,size_t n) {
    std::ofstream stream(file,std::ios::binary);
    stream.exceptions(std::ios::badbit|std::ios::failbit);
    stream.write(reinterpret_cast<const char*>(ptr),sizeof(T)*n);
    stream.close();
}
template<class T> void load(const fs::path& file,T* ptr,size_t n) {
    if(fs::file_size(file)!=n*sizeof(T))throw std::runtime_error("diagnostic snapshot layout mismatch");
    std::ifstream stream(file,std::ios::binary);
    stream.exceptions(std::ios::badbit|std::ios::failbit);
    stream.read(reinterpret_cast<char*>(ptr),sizeof(T)*n);
}
template<class T> void transfer(const fs::path& file,Buffer<T>& buf,bool write) {
    std::vector<T> temp(buf.size());
    if(write){buf.read(temp.data());save(file,temp.data(),temp.size());}
    else {load(file,temp.data(),temp.size());buf.upload(temp.data());}
}
inline void snapshot(fs::path path,MapOwner& ref,int w,int h,int m,Texture* depths,bool write) {
    if(write) {
        if(!fs::create_directories(path))throw std::runtime_error("refusing to overwrite snapshot");
        int meta[3]={w,h,m};save(path/"layout",meta,3);
    }else{
        int meta[3];
        load(path/"layout",meta,3);
        if(meta[0]!=w || meta[1]!=h || meta[2]!=m)throw std::runtime_error("incorrect snapshot dimensions");
    }
    transfer(path/"plane",ref.plane,write);
    transfer(path/"state",ref.state,write);
    transfer(path/"views",ref.views,write);
    std::vector<float> tmp(size_t(w)*h);
    size_t pitch=sizeof(float)*w;
    for(int k=0;k<m;k++) {
        auto file=path/("depth"+std::to_string(k));
        if(write){
            CUDA(cudaMemcpy2DFromArray(tmp.data(),pitch,depths[k].data,0,0,pitch,h,cudaMemcpyDeviceToHost));
            save(file,tmp.data(),tmp.size());
        }else{
            load(file,tmp.data(),tmp.size());
            depths[k].set(tmp.data(),cudaMemcpyHostToDevice);
        }
    }
}
// End-of-matching diagnostic. Fusion uses only the world plane and
// classification, never the previous sources or the random generator.
// Plane memory is [nx,ny,nz,Z], with Z in the local camera.
inline void fields(fs::path folder,const std::vector<View>& scene,std::vector<MapOwner>& maps,bool write){
    const int count=int(scene.size()),w=scene[0].cam.width,h=scene[0].cam.height;
    std::vector<int> header={w,h,count};
    for(auto& c:scene)header.push_back(c.id);
    if(write){
        if(!fs::create_directories(folder))throw std::runtime_error("refusing to overwrite map directory");
        save(folder/"layout",header.data(),header.size());
    }else{
        std::vector<int> input(header.size());
        load(folder/"layout",input.data(),input.size());
        if(header!=input)throw std::runtime_error("diagnostic size or camera order mismatch");
    }
    for(int i=0;i<count;i++){
        if(!write){
            maps[i].plane.reset(size_t(w)*h);
            maps[i].state.reset(size_t(w)*h);
        }
        transfer(folder/(std::to_string(i)+".plane"),maps[i].plane,write);
        transfer(folder/(std::to_string(i)+".state"),maps[i].state,write);
    }
    std::cout<<"diagnostic "<<(write?"saved ":"loaded ")<<count<<" maps, "<<size_t(w)*h*count*17<<" bytes"<<std::endl;
}
inline void replay(const Config& cfg,const std::vector<View>& scene,const std::vector<cv::Mat>& gray,int last) {
    int m=int(scene.size()),w=gray[0].cols,h=gray[0].rows,n=w*h;
    std::vector<cv::Mat> low(m);
    cv::Mat f,small,bytes;
    gray[0].convertTo(f,CV_32F);
    cv::resize(f,small,{int(std::round(float(w)/(1<<last))),int(std::round(float(h)/(1<<last)))},0,0,cv::INTER_LINEAR);
    small.convertTo(bytes,CV_8U);
    low[0]=fineEdges(bytes);
    Scale scale(m);
    std::vector<MapOwner> maps(m);
    maps[0]=MapOwner(n);
    scale.w=w;scale.h=h;
    Layers layers;
    if(cfg.team && cfg.layered)layers.create(w,h,m,cfg.halfImages,cfg.byteLayers);
    auto images=std::make_unique<Texture[]>(m);
    auto depths=std::make_unique<Texture[]>(m);
    for(int i=0;i<m;i++){
        scale.cams[i]=scene[i].cam;
        images[i].create(w,h,cfg.halfImages);depths[i].create(w,h);
        gray[i].convertTo(f,cfg.halfImages?CV_16F:CV_32F);
        images[i].set(f.data,cudaMemcpyHostToDevice);
        if(layers.tex && cfg.byteLayers)layers.loadBytes(i,w,h,gray[i].data,gray[i].step);
        else if(layers.tex)layers.load(i,images[i]);
    }
    EdgePlan plan;plan.initialize(gray[0],last-1);
    scale.label[0]=plan.labels(0,w,h);
    scale.edges[0]=fineEdges(gray[0]);
    Scratch mem(n,low[0].total());
    std::cout<<"scale "<<last<<" "<<w<<"x"<<h<<" prepare_cpu_s 0 wait_and_upload_s 0 device_free_MB 0"<<std::endl;
    snapshot(cfg.replay,maps[0],w,h,m,depths.get(),false);
    auto start=Clock::now();
    visit(cfg,scene,scale,low,images.get(),depths.get(),layers.tex,maps,mem,last,1,0);
    CUDA(cudaDeviceSynchronize());
    std::cout<<"diagnostic_visit_s "<<since(start)<<std::endl;
    if(!cfg.dump.empty()){
        if(!fs::create_directories(cfg.dump))throw std::runtime_error("refusing to overwrite diagnostic output");
        transfer(fs::path(cfg.dump)/"plane",maps[0].plane,true);
        transfer(fs::path(cfg.dump)/"state",maps[0].state,true);
        transfer(fs::path(cfg.dump)/"views",maps[0].views,true);
    }
}
}
