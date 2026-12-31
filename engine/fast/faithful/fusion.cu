#include <cub/device/device_select.cuh>
#include <opencv2/imgcodecs.hpp>
#include <fstream>
#include <chrono>
#include <iostream>
#include <omp.h>
#include "fusion.cuh"
#include "bound.cuh"
#include "sight.cuh"
#include "pictures.cuh"
#include "../output/prepare.cuh"

namespace idpe {
struct MaskColor {
    Buffer<uchar3> color;
    Buffer<uchar> block;
    Buffer<unsigned> owner,until;
};
using Clock=std::chrono::steady_clock;
static double seconds(Clock::time_point t) {return std::chrono::duration<double>(Clock::now()-t).count();}
void fuse(const std::vector<View>& scene, std::vector<MapOwner>& maps,
          const std::string& filename,const Config& config,cloud::Preparation* file) {
    const int m=scene.size(), w=scene[0].cam.width, h=scene[0].cam.height;
    const int n=w*h;
    auto start=Clock::now();
    std::vector<cv::Mat> rgb(m),blocks(m);
    #pragma omp parallel for num_threads(config.threads) schedule(dynamic)
    for(int i=0;i<m;i++) {
        if(!config.decoded)rgb[i]=cv::imread(scene[i].jpeg,cv::IMREAD_COLOR);
        if(!scene[i].block.empty()) blocks[i]=cv::imread(scene[i].block,cv::IMREAD_GRAYSCALE);
    }
    std::vector<Frame> frames(m);
    std::vector<MaskColor> mem(m);
    for(int i=0;i<m;i++) {
        maps[i].views.reset();
        if(!config.decoded && (rgb[i].cols!=w || rgb[i].rows!=h || !rgb[i].isContinuous()))
            throw std::runtime_error("Missing or inconsistent color image "+scene[i].jpeg);
        auto& f=mem[i];
        f.color.reset(n); f.owner.reset(n);
        if(config.decoded)config.decoded->color(i,f.color.get());
        else f.color.upload(reinterpret_cast<uchar3*>(rgb[i].data));
        f.owner.fill(255);
        if(config.boundFusion){f.until.reset(n);f.until.fill(255);}
        rgb[i].release();
        if(!scene[i].block.empty()) {
            if(blocks[i].cols!=w || blocks[i].rows!=h || !blocks[i].isContinuous())
                throw std::runtime_error("Missing or inconsistent mask "+scene[i].block);
            f.block.reset(n); f.block.upload(blocks[i].data);
            blocks[i].release();
        }
        frames[i]={scene[i].cam,maps[i].plane.get(),maps[i].state.get(),
                   f.color.get(),f.owner.get(),f.block.get(),f.until.get(),config.rule};
    }
    double read=seconds(start);
    Buffer<Partners> partner(1);
    Buffer<Vertex> sparse(n),dense(n);
    Buffer<unsigned> votes(n),cur(n),other(n),count(1);
    Buffer<uchar> ok(n),bytes(config.writer?0:15ull*n);
    cloud::Segments segments;
    Buffer<int> selected(1);
    size_t temp_size=0;
    CUDA(cub::DeviceSelect::Flagged(nullptr,temp_size,sparse.get(),ok.get(),dense.get(),selected.get(),n));
    Buffer<uchar> temp(temp_size);
    size_t total=0;
    std::vector<std::vector<uchar>> pieces(m);
    sight::Fields records(scene,config.sightGrid,config.sight!=0);
    auto write=[&](int i,int points){
        if(points) {
            uchar* dest=config.writer?segments.reserve(points):bytes.get();
            pack<<<(points+255)/256,256>>>(dense.get(),dest,points);
            if(!config.writer){
                pieces[i].resize(15ull*points);
                CUDA(cudaMemcpy(pieces[i].data(),dest,pieces[i].size(),cudaMemcpyDeviceToHost));
            }
        }
        total+=points;
    };
    for(int i=0;i<m;i++) {
        Partners p{};
        p.cam[0]=frames[i];
        p.count=scene[i].src.size();
        for(int j=0;j<p.count;j++) p.cam[j+1]=frames[scene[i].src[j]];
        partner.upload(&p);
        ok.fill();
        auto [first,rounds]=config.boundFusion?
            boundedCandidates(partner.get(),n,cur,other,votes.get(),count,ok.get(),sparse.get()):
            collectCandidates(partner.get(),n,cur,other,votes.get(),count,ok.get(),sparse.get(),config.pruneFusion);
        CUDA(cub::DeviceSelect::Flagged(temp.get(),temp_size,sparse.get(),ok.get(),dense.get(),selected.get(),n));
        int points=selected.scalar();
        if(config.sight)records.capture(i,frames[i].c,sparse.get(),ok.get(),dense.get(),points);
        else write(i,points);
        if(config.profile) std::cout<<"fusion "<<scene[i].id<<" "<<first<<" candidates, "<<rounds<<" rounds, "<<points<<" points\n";
    }
    if(config.sight){
        size_t before=0;
        for(int i=0;i<m;i++){
            int size=records.count(i);
            if(!size)continue;
            before+=size;
            auto source=records.filter(i,config.sight,ok.get());
            CUDA(cub::DeviceSelect::Flagged(temp.get(),temp_size,source,ok.get(),dense.get(),selected.get(),size));
            int points=selected.scalar();
            write(i,points);
            records.release(i);
        }
        std::cout<<"sight "<<config.sight<<" grid "<<config.sightGrid<<" before "<<before<<" removed "<<before-total<<std::endl;
    }
    double solve=seconds(start)-read;
    if(file && file->enabled())file->write(segments,config.threads);
    else if(config.writer)segments.write(filename,config.writer>3?1:config.writer,config.threads);
    else{
        std::ofstream f(filename,std::ios::binary);
        f.exceptions(std::ios::failbit|std::ios::badbit);
        f<<cloud::header(total);
        for(const auto& a:pieces) if(!a.empty()) f.write(reinterpret_cast<const char*>(a.data()),a.size());
        f.close();
    }
    std::cout<<"points "<<total<<" color_s "<<read<<" fusion_s "<<solve
             <<" ply_s "<<seconds(start)-read-solve<<std::endl;
}
}
