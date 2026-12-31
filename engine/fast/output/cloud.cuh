// An array of device byte ranges, each containing complete, tightly packed
// 15-byte DPE vertices. Parallel writes target disjoint ranges of the file.
#pragma once
#include "common.h"
#include <algorithm>
#include <cstring>
#include <cerrno>
#include <string>
#include <unistd.h>
#include <fcntl.h>
#include <omp.h>
#include <sys/mman.h>
#include <sys/statvfs.h>
#include <sys/vfs.h>
#include <linux/magic.h>
namespace idpe::cloud {
inline std::string header(size_t n) {
    return "ply\nformat binary_little_endian 1.0\nelement vertex "+std::to_string(n)+
           "\nproperty float x\nproperty float y\nproperty float z\nproperty uchar diffuse_blue\n"
           "property uchar diffuse_green\nproperty uchar diffuse_red\nend_header\n";
}
struct Disk {
    std::string name;
    int fd;
    size_t size;
    uchar* map=nullptr;
    bool committed=false;
    Disk(const std::string& path,size_t bytes):name(path),size(bytes) {
        fd=open(name.c_str(),O_RDWR|O_CREAT|O_EXCL|O_CLOEXEC,0644);
        if(fd<0)throw std::runtime_error("creating "+name+" failed: "+strerror(errno));
    }
    Disk(const Disk&)=delete;
    ~Disk(){
        if(map)munmap(map,size);
        if(fd>=0)close(fd);
        if(!committed)unlink(name.c_str());
    }
    void begin(int threads,bool touch){
        struct statvfs fs{};
        struct statfs type{};
        bool tmp=!fstatfs(fd,&type) && type.f_type==TMPFS_MAGIC && !fstatvfs(fd,&fs) &&
                  fs.f_bavail*fs.f_frsize>size*1.5+(512ull<<20);
        int status=tmp?(ftruncate(fd,size)?errno:0):posix_fallocate(fd,0,size);
        if(status)throw std::runtime_error("reserving PLY failed: "+std::string(strerror(status)));
        auto p=mmap(nullptr,size,PROT_READ|PROT_WRITE,MAP_SHARED,fd,0);
        if(p==MAP_FAILED)throw std::runtime_error("mapping PLY failed");
        map=static_cast<uchar*>(p);
        if(!touch)return;
        constexpr int block=2<<20;
        #pragma omp parallel for num_threads(threads) schedule(static)
        for(long j=0;j<long(size);j+=block){
            size_t n=std::min<size_t>(block,size-j);
#if defined(MADV_POPULATE_WRITE)
            if(madvise(map+j,n,MADV_POPULATE_WRITE)==0)continue;
#endif
            for(size_t i=0;i<n;i+=4096)map[j+i]=0;
        }
    }
    void finish(){
        int a=munmap(map,size);map=nullptr;
        int b=close(fd);fd=-1;
        if(a || b)throw std::runtime_error("could not finish PLY");
        committed=true;
    }
};
struct Pin {
    uchar* p=nullptr;
    explicit Pin(size_t n){CUDA(cudaMallocHost(&p,n));}
    ~Pin(){if(p)cudaFreeHost(p);}
};
struct Range {const uchar* device;size_t size;};
struct Segments {
    std::vector<Buffer<uchar>> owned;
    std::vector<Range> parts;
    size_t count=0;
    void add(const uchar* p,size_t n){
        if(!n)return;
        parts.push_back({p,n*15});count+=n;
    }
    uchar* reserve(size_t n){
        if(!n)return nullptr;
        owned.emplace_back(n*15);
        auto p=owned.back().get();
        add(p,n);return p;
    }
    // Accept all source pieces without concatenation or a separate staging
    // pass in device memory. Only the transfer thread submits CUDA work.
    void copy(uchar* dst,int mode,int threads)const{
        if(mode==1){
            for(auto q:parts){CUDA(cudaMemcpy(dst,q.device,q.size,cudaMemcpyDeviceToHost));dst+=q.size;}
            return;
        }
        constexpr size_t bytes=16ull<<20;
        Pin pin(bytes*2);
        std::vector<Range> chunks;
        std::vector<size_t> offset;
        size_t n=0;
        for(auto q:parts){
            for(size_t i=0;i<q.size;i+=bytes){
                offset.push_back(n);
                size_t size=std::min(bytes,q.size-i);
                chunks.push_back({q.device+i,size});n+=size;
            }
        }
        cudaError_t status=cudaSuccess;
        #pragma omp parallel num_threads(threads)
        {
            int tid=omp_get_thread_num(),width=omp_get_num_threads();
            for(size_t i=0;i<=chunks.size();i++){
                if(tid==0 && i<chunks.size() && status==cudaSuccess){
                    auto r=chunks[i];
                    status=cudaMemcpy(pin.p+(i&1)*bytes,r.device,r.size,cudaMemcpyDeviceToHost);
                }
                if(i && (tid!=0 || width==1)){
                    size_t a=i-1,extent=chunks[a].size;
                    size_t step=(extent+std::max(1,width-1)-1)/std::max(1,width-1);
                    size_t begin=std::max(tid-1,0)*step;
                    if(begin<extent)std::memcpy(dst+offset[a]+begin,pin.p+(a&1)*bytes+begin,std::min(extent-begin,step));
                }
                #pragma omp barrier
            }
        }
        CUDA(status);
    }
    void write(const std::string& filename,int mode,int threads)const{
        auto pre=header(count);
        Disk output(filename,pre.size()+count*15);
        output.begin(threads,mode!=3);
        std::memcpy(output.map,pre.data(),pre.size());
        if(count)copy(output.map+pre.size(),mode,threads);
        output.finish();
    }
};
}
