// JPEG entropy and integer inverse transform kernels are from the local
// T0-Revisited project. The batch scheduling follows FastDPE's decode.cu.
// Only the standard interleaved 4:2:0 JPEGs used by the benchmark are supported.
#include "pictures.cuh"
#include <cub/block/block_scan.cuh>
#include <omp.h>
#include <future>
#include <filesystem>
#include <climits>
#include <memory>
#include <cstdio>
#include "t0/entropy.cuh"
#include "t0/inverse.cuh"
namespace idpe::pictures {
namespace {
using namespace entropy;
using entropy::check;
constexpr int up(int n,int k){return (n+k-1)/k;}
template<class T> auto upload(const std::vector<T>& a) {
    Buffer<T> b(a.size());
    b.upload(a.data());return b;
}
std::vector<u8> bytes(const std::string& name) {
    auto count=std::filesystem::file_size(name);
    check(count>0 && count<(128ull<<20),"JPEG size");
    std::vector<u8> result(count);
    auto f=std::fopen(name.c_str(),"rb");
    if(!f)throw std::runtime_error("Cannot open "+name);
    size_t got=std::fread(result.data(),1,count,f);
    std::fclose(f);
    if(got!=count)throw std::runtime_error("Short read from "+name);
    return result;
}
struct Batch {
    Frame format;
    int stride=0;
    std::unique_ptr<u32[]> data;
    std::vector<int> lengths;
    void prepare(const std::vector<std::string>& files,int threads){
        check(!files.empty() && files.size()<=65535,"image count");
        size_t widest=0;
        for(auto& f:files) widest=std::max(widest,size_t(std::filesystem::file_size(f)));
        check(widest<(128ull<<20),"JPEG size");
        stride=up(widest+16,128)*32;
        check(size_t(stride)*files.size()<INT_MAX,"compressed input too large");
        data.reset(new u32[size_t(stride)*files.size()]);
        lengths.resize(files.size());
        std::vector<Frame> frames(files.size());
        std::string error;
        #pragma omp parallel for num_threads(threads) schedule(dynamic)
        for(int i=0;i<int(files.size());i++)try{
            auto a=bytes(files[i]);
            auto& f=frames[i];
            f=parse(a.data(),a.size());
            u8* dst=reinterpret_cast<u8*>(data.get()+size_t(i)*stride);
            lengths[i]=copy_scan(dst,a.data()+f.first,f.length);
            check(lengths[i]>0,"empty scan");
            std::fill(dst+lengths[i],dst+lengths[i]+16,255);
        }catch(const std::exception& e){
            #pragma omp critical
            error=e.what();
        }
        if(!error.empty())throw std::runtime_error(error);
        format=frames.front();
        for(const auto& f:frames){
            check(f.width==format.width && f.height==format.height,"nonuniform size");
            check(f.huff==format.huff&&f.q[0]==format.q[0]&&f.q[1]==format.q[1],"nonuniform tables");
        }
    }
    template<int Chunk=1024>
    Pictures decode(){
        const int n=int(lengths.size()),units=format.mcus(),segments=up(stride*4,Chunk);
        check(units>0&&units<(1<<20) && int64_t(format.width)*format.height*n<INT_MAX,"scene size");
        size_t slots=size_t(n)*segments;
        Tables t(format,true,true);
        Pictures out;out.w=format.width;out.h=format.height;out.n=n;
        out.raw.reset(out.stride()*n);
        Buffer<u32> stream(size_t(stride)*n),a(slots),b(slots),prefix(slots),status(2);
        Buffer<Entry> entries(slots);
        Buffer<short> coeff(size_t(n)*units*384);
        auto code=upload(t.t),duo=upload(t.duo);
        auto sizes=upload(lengths);
        for(int i=0;i<2;i++)CUDA(cudaMemcpyToSymbol(quant,format.q[i].data(),64,i*64));
        stream.upload(data.get());
        swap_order<<<up(int(stream.size()),256),256>>>(stream.get(),stream.get(),stream.size());
        dim3 grid(up(segments,128),n);
        Job job{stream.get(),code.get(),entries.get(),prefix.get(),status.get(),coeff.get(),0,units,segments,sizes.get(),stride,256};
        status.fill();coeff.fill();
        reconcile<Chunk,0><<<grid,128>>>(job,b.get(),a.get());
        reconcile<Chunk,1><<<grid,128>>>(job,a.get(),b.get());
        int repairs=0;
        do{
            CUDA(cudaMemsetAsync(status.get(),0,4));
            reconcile<Chunk,2><<<grid,128>>>(job,b.get(),a.get());
            std::swap(a,b);
            check(++repairs<=64,"entropy carry convergence");
        }while(status.scalar());
        locations<Chunk><<<n,256>>>(job);
        job.code=duo.get();
        recover<Chunk,true><<<grid,128>>>(job);
        restore_dc<<<dim3(n,3),256>>>(coeff.get(),units,status.get());
        inverse<4,true><<<dim3(up(units,4),n),192>>>(coeff.get(),out.raw.get(),out.w,out.h,up(out.w,16),units);
        CUDA(cudaGetLastError());
        u32 flags[2];status.read(flags);
        check(!flags[1],"invalid entropy payload");
        return out;
    }
};
__global__ void fillBgr(Image im,uchar3* out) {
    int x=blockIdx.x*blockDim.x+threadIdx.x,v=blockIdx.y*blockDim.y+threadIdx.y;
    if(x<im.w && v<im.h) out[v*im.w+x]=im.bgr(x,v);
}
}
Pictures read(const std::vector<std::string>& files,int threads) {
    auto init=std::async(std::launch::async,[]{CUDA(cudaSetDevice(0));});
    Batch data;data.prepare(files,threads);
    init.get();CUDA(cudaSetDevice(0));
    return data.decode();
}
void Pictures::color(int i,uchar3* bgr)const{
    fillBgr<<<dim3((w+31)/32,(h+7)/8),dim3(32,8)>>>((*this)[i],bgr);
    CUDA(cudaGetLastError());
}
}
