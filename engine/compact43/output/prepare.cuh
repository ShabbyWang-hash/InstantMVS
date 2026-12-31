// Hide page allocation under matching. No image, map or point-count
// metadata is read to choose the size. Write only complete PLY bytes.
#pragma once
#include "cloud.cuh"
#include <future>
#include <memory>
namespace idpe::cloud {
class Preparation {
    struct Reservation {
        Disk file;
        bool pinned=false;
        Reservation(const std::string& name,size_t bytes):file(name,bytes){}
        Reservation(const Reservation&)=delete;
        ~Reservation(){if(pinned)cudaHostUnregister(file.map);}
        void unpin(){
            if(pinned){CUDA(cudaHostUnregister(file.map));pinned=false;}
        }
        // The final vertex count can be on either side of the estimate.
        // Keep the existing pages in the file while remapping larger files.
        void commit(const Segments& parts,int threads){
            auto info=header(parts.count);
            size_t bytes=15*parts.count+info.size();
            if(!file.map || bytes>file.size){
                unpin();
                if(file.map){
                    if(munmap(file.map,file.size))throw std::runtime_error("unmapping PLY estimate failed");
                    file.map=nullptr;
                }
                file.size=bytes;
                file.begin(threads,true);
            }
            std::memcpy(file.map,info.data(),info.size());
            if(parts.count)parts.copy(file.map+info.size(),1,threads);
            unpin();
            if(bytes<file.size && ftruncate(file.fd,bytes))
                throw std::runtime_error("shortening PLY failed");
            file.finish();
        }
    };
    std::future<std::unique_ptr<Reservation>> task;
public:
    Preparation(const std::string& name,size_t pixels,int mode,int threads){
        if(mode<4)return;
        size_t capacity=pixels/(mode==4?8:4);
        size_t bytes=capacity*15+256;
        int device=0;
        if(mode==6)CUDA(cudaGetDevice(&device));
        task=std::async(std::launch::async,[name,bytes,threads,mode,device](){
            auto r=std::make_unique<Reservation>(name,bytes);
            struct statfs type{};
            struct statvfs fs{};
            // A speculative allocation on a physical filesystem would cause
            // extra I/O. Only reserve known-size ranges there, at commit.
            if(!fstatfs(r->file.fd,&type) && type.f_type==TMPFS_MAGIC
                && !fstatvfs(r->file.fd,&fs) && fs.f_bavail*fs.f_frsize>bytes*3+(2ull<<30)
                && bytes<=(2ull<<30)){
                r->file.begin(std::min(threads,6),true);
                if(mode==6){
                    CUDA(cudaSetDevice(device));
                    CUDA(cudaHostRegister(r->file.map,r->file.size,cudaHostRegisterDefault));
                    r->pinned=true;
                }
            }
            return r;
        });
    }
    Preparation(const Preparation&)=delete;
    bool enabled()const{return task.valid();}
    void write(const Segments& parts,int threads){
        if(!enabled())throw std::runtime_error("missing output reservation");
        task.get()->commit(parts,threads);
    }
};
}
