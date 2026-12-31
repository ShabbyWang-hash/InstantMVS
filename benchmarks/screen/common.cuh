#pragma once
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>
#include <utility>
#include <chrono>
#include <cmath>

#define HD __host__ __device__ __forceinline__
#define DEV __device__ __forceinline__
inline void checked(cudaError_t err, const char *arg, const char *file, int line) {
    if (err != cudaSuccess) throw std::runtime_error(std::string(file)+":"+std::to_string(line)+" "+arg+" - "+cudaGetErrorString(err));
}
#define GPU(expr) checked((expr),#expr,__FILE__,__LINE__)
inline void require(bool ok,const std::string& s) { if (!ok) throw std::runtime_error(s); }
using u8 = unsigned char;
using u32 = unsigned;
using u64 = unsigned long long;
struct Timer {
    using Clock=std::chrono::steady_clock;
    Clock::time_point start=Clock::now();
    double ms() const {return std::chrono::duration<double,std::milli>(Clock::now()-start).count();}
};
HD int divup(int x,int d) {return (x+d-1)/d;}
HD float sq(float x) { return x*x; }
HD float saturate(float x) { return fminf(fmaxf(x,0.f),1.f); }
HD float clampf(float x,float lo,float hi) { return fminf(fmaxf(x,lo),hi); }
struct Vec {
    float x,y,z;
    HD Vec operator+(Vec b)const {return {x+b.x,y+b.y,z+b.z};}
    HD Vec operator-(Vec b)const {return {x-b.x,y-b.y,z-b.z};}
    HD Vec operator*(float s)const {return {x*s,y*s,z*s};}
    HD float dot(Vec b)const {return x*b.x+y*b.y+z*b.z;}
    HD Vec cross(Vec b)const {return {y*b.z-z*b.y,z*b.x-x*b.z,x*b.y-y*b.x};}
    HD float norm2()const {return dot(*this);}
    HD float norm()const {return sqrtf(norm2());}
    HD Vec unit()const {return *this*(1.f/sqrtf(fmaxf(1e-30f,norm2())));}
};
struct Rotation {
    Vec a,b,c;
    HD Vec mul(Vec x)const {return {a.dot(x),b.dot(x),c.dot(x)};}
    HD Vec trans(Vec x)const {return a*x.x+b*x.y+c*x.z;}
};
HD u32 mix32(u32 x) {
    x^=x>>16;x*=0x7feb352dU;x^=x>>15;x*=0x846ca68bU;x^=x>>16;return x;
}
template <class T> struct Buf {
    T *p=nullptr;
    size_t size=0;
    Buf()=default;
    explicit Buf(size_t n) {alloc(n);}
    Buf(const Buf&)=delete;
    Buf& operator=(const Buf&)=delete;
    Buf(Buf&& o) noexcept { swap(o); }
    Buf& operator=(Buf&& o) noexcept {swap(o);return *this;}
    void swap(Buf& o) {std::swap(p,o.p);std::swap(size,o.size);}
    void release() {if(p) GPU(cudaFree(p));p=nullptr;size=0;}
    ~Buf(){if(p) cudaFree(p);}
    void alloc(size_t n) {if(n==size)return;release();if(n) GPU(cudaMalloc(&p,n*sizeof(T)));size=n;}
    void zero(){GPU(cudaMemsetAsync(p,0,size*sizeof(T)));}
    void upload(const std::vector<T>& v) {alloc(v.size());GPU(cudaMemcpy(p,v.data(),size*sizeof(T),cudaMemcpyHostToDevice));}
    void read(T* dest, size_t n)const{require(n<=size,"device buffer overrun");GPU(cudaMemcpy(dest,p,n*sizeof(T),cudaMemcpyDeviceToHost));}
    T get(size_t i=0)const {T a;require(i<size,"index outside buffer");GPU(cudaMemcpy(&a,p+i,sizeof(T),cudaMemcpyDeviceToHost));return a;}
};
