// A surface-first solver. The only reused components are scene I/O,
// packed JPEG decoding, CUDA allocation and the colored PLY writer.
#include "cameras.cuh"
#include "images.cuh"
#include "stack.cuh"
#include "solve.cuh"
#include "consensus.cuh"
#include "emit.cuh"
#include <climits>
namespace idpe::focus {
Controls parse(int argc,char** argv,fs::path& dump){
    Controls c;
    for(int i=2;i<argc;i++){
        std::string a=argv[i];
        auto next=[&](){if(++i==argc)throw std::runtime_error("missing value for "+a);return std::string(argv[i]);};
        if(a=="--pitch")c.pitch=std::stoi(next());
        else if(a=="--views")c.views=std::stoi(next());
        else if(a=="--bins")c.bins=std::stoi(next());
        else if(a=="--peaks")c.peaks=std::stoi(next());
        else if(a=="--pool")c.pool=std::stoi(next());
        else if(a=="--storage")c.storage=std::stoi(next());
        else if(a=="--slab")c.slab=std::stoi(next());
        else if(a=="--common")c.common=std::stof(next());
        else if(a=="--tilt")c.tilt=std::stof(next());
        else if(a=="--evidence")c.evidence=std::stoi(next());
        else if(a=="--search")c.search=std::stoi(next());
        else if(a=="--passes")c.passes=std::stoi(next());
        else if(a=="--stride")c.stride=std::stoi(next());
        else if(a=="--min-votes")c.minVotes=std::stoi(next());
        else if(a=="--accept")c.accept=std::stof(next());
        else if(a=="--slope")c.slope=std::stof(next());
        else if(a=="--regularizer")c.regularizer=std::stof(next());
        else if(a=="--range")c.range=std::stof(next());
        else if(a=="--threads")c.threads=std::stoi(next());
        else if(a=="--writer")c.writer=std::stoi(next());
        else if(a=="--seed")c.seed=std::stoul(next());
        else if(a=="--verify")c.verify=true;
        else if(a=="--profile")c.profile=true;
        else if(a=="--dump")dump=next();
        else throw std::runtime_error("unknown focus option "+a);
    }
    if(c.pitch<4 || c.pitch>128 || c.views<1 || c.views>=MAX_IMAGES ||
       (c.bins!=64&&c.bins!=128&&c.bins!=256&&c.bins!=512)||c.peaks<1||c.peaks>maxima ||
       c.pool<0 || c.pool>4 || (c.storage!=16 && c.storage!=32) || c.slab<0 || (c.pool && !c.evidence) ||
       !(c.common>=0 && c.common<=.99f) || !(c.tilt>=0 && c.tilt<=4) || (c.tilt>0 && c.pool<3) ||
       c.evidence<0 || c.evidence>4 || c.search<0 || c.search>4 || c.passes<0 || c.passes>5 || c.stride<1 || c.stride>c.pitch ||
       c.minVotes<0 || c.minVotes>c.views || !(c.accept>=0 && c.accept<3) || !(c.slope>=0 && c.slope<=4) ||
       !(c.regularizer>0 && c.regularizer<100) || !(c.range>0 && c.range<50) ||
       c.threads<1 || c.threads>128 || c.writer<1 || c.writer>5)
        throw std::invalid_argument("invalid focus parameters");
    return c;
}
template<class T>
std::vector<T> readback(const Buffer<T>& b,const fs::path& path,const char* file){
    std::vector<T> h(b.size());b.read(h.data());
    if(!path.empty()){
        fs::create_directories(path);
        std::ofstream f(path/file,std::ios::binary);
        f.write(reinterpret_cast<const char*>(h.data()),h.size()*sizeof(T));
        if(!f)throw std::runtime_error("cannot dump focus charts");
    }
    return h;
}
void audit(const std::vector<Eye>& lenses,Grid grid,const Buffer<Chart>& chosen,const Buffer<Bank>& bank,
           const fs::path& path){
    auto h=readback(chosen,path,"chosen");
    auto m=readback(bank,path,"modes");
    int bad=0,active=0,initial=0;
    for(int i=0;i<grid.size();i++){
        const auto& l=lenses[grid.ref(i)];
        auto valid=[&](Chart q){
            return std::isfinite(q.score)&&std::isfinite(q.confidence)&&std::isfinite(q.step)
                &&std::isfinite(q.contrast)&&!(q.mask>>l.count)
                &&(q.p.x==0?(!q.p.y&&!q.p.z):l.inside(q.p));
        };
        for(const auto& a:m[i].c)if(!valid(a))bad++;
        if(!valid(h[i]))bad++;
        initial+=m[i].c[0].p.x>0;
        active+=h[i].p.x>0;
    }
    std::cout<<"check 0 bad "<<bad<<" candidates "<<initial<<" supported "<<active<<" sites "<<grid.size()<<std::endl;
    if(bad)throw std::runtime_error("invalid focus charts");
}
int execute(int argc,char** argv){
    if(argc<2)throw std::runtime_error("usage: focus ROOT [options]");
    Clock time;fs::path dump;
    Controls c=parse(argc,argv,dump);time.active=c.profile;
    fs::path root=argv[1];
    if(fs::exists(root/"DPE/DPE.ply"))throw std::runtime_error("output already exists");
    auto views=loadViews(root);auto eyes=calibrate(root,views);
    std::vector<std::string> files;
    for(const auto& v:views)files.push_back(v.jpeg);
    auto pictures=pictures::read(files,c.threads);
    if(int64_t(pictures.w)*pictures.h*pictures.n>INT_MAX)throw std::runtime_error("focus scene exceeds index range");
    Buffer<Eye> lenses(eyes.size());lenses.upload(eyes.data());
    time.mark("input");
    Images images(pictures,lenses.get());auto rig=images.r;
    Grid grid{ceilDiv(rig.w,c.pitch),ceilDiv(rig.h,c.pitch),rig.m,c.pitch,rig.w,rig.h};
    std::cout<<"Focus "<<rig.m<<" views "<<rig.w<<" x "<<rig.h<<" sites "<<grid.size()
             <<" bins "<<c.bins<<" peaks "<<c.peaks<<" pitch "<<c.pitch<<std::endl;
    Buffer<Bank> bank(grid.size());Buffer<Chart> chosen(grid.size());
    time.mark("pyramid");
    if(!c.pool)acquire(rig,grid,bank.get(),c);
    else if(c.storage==32)stack<float2>(rig,grid,bank.get(),c,time);
    else stack<half2>(rig,grid,bank.get(),c,time);
    time.mark("spectrum",c.search);
    if(!dump.empty())readback(bank,dump,"initial");
    refine<<<ceilDiv(grid.size()*c.peaks,4),dim3(32,4)>>>(rig,grid,bank.get(),c);
    time.mark("eliminate");
    select<<<ceilDiv(grid.size(),128),128>>>(rig,grid,bank.get(),chosen.get(),c);
    time.mark("consensus");
    if(c.verify || !dump.empty())audit(eyes,grid,chosen,bank,dump);
    write(root,rig,grid,chosen.get(),pictures,c,time);
    std::cout<<"internal_seconds "<<std::chrono::duration<double>(Clock::Time::now()-time.started).count()<<std::endl;
    return 0;
}
}
int main(int argc,char** argv){
    try{return idpe::focus::execute(argc,argv);}
    catch(const std::exception& e){std::cerr<<e.what()<<std::endl;return 2;}
}
