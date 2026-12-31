// Core data types adapted from DPE-MVS, revision 129e653. See LICENSE.
#pragma once
#include <cuda_runtime.h>
#include <curand_kernel.h>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cfloat>
#include <algorithm>
#include <string>
#include <vector>
#include <stdexcept>
#define MAX_IMAGES 32
#define NEIGHBOUR_NUM 9
#define MAX_SEARCH_RADIUS 4096
#ifndef MAX
#define MAX(a,b) ((a) < (b) ? (b) : (a))
#endif
#ifndef MIN
#define MIN(a,b) ((a) > (b) ? (b) : (a))
#endif
using uchar = unsigned char;

struct Camera {
	float K[9];
	float R[9];
	float t[3];
	float c[3];
	int height;
	int width;
	float depth_min;
	float depth_max;
};
enum RunState {
	FIRST_INIT,
	REFINE_INIT,
	REFINE_ITER
};
enum PixelState {
	WEAK,
	STRONG,
	UNKNOWN
};
struct PatchMatchParams {
	int max_iterations = 3;
	int num_images = 5;
	float sigma_spatial = 5.0f;
	float sigma_color = 3.0f;
	int top_k = 4;	// ETH3D: 4 TAT: 8
	float depth_min = 0.0f;
	float depth_max = 1.0f;
	bool geom_consistency = false;
	int strong_radius = 5;
	int strong_increment = 2;
	int weak_radius = 5;
	int weak_increment = 5;
	bool use_APD = true;
	//=====================================================
	bool use_edge = true;		// 强像素的感受野扩展（采样）
	bool use_limit = true;  	// 弱像素三角构成的边缘限制
	bool use_label = true;		// 弱像素的感受野扩展（采样）
	bool use_radius = true;		// 自适应调整弱像素匹配代价计算策略
	bool high_res_img = true;  // ETH：true TAT：false（在ETH3D这种大分辨率上效果好，说明尽量不要用小分辨率）
	int max_scale_size = 1;
	int scale_size = 1;
	//=====================================================
	int weak_peak_radius = 2;
	int rotate_time = 4;
	float ransac_threshold = 0.005;
	float geom_factor = 0.2f;
	RunState state;
};
struct cudaTextureObjects {
	cudaTextureObject_t images[MAX_IMAGES];
};
struct DataPassHelper {
    unsigned long long seed;
    cudaTextureObject_t layered;
    int layer_indices[MAX_IMAGES];
    float *next_costs;
    unsigned *next_views;
	int width;
	int height;
	int low_width;
	int low_height;
	int ref_index;
	cudaTextureObjects *texture_objects_cuda;
	cudaTextureObjects *texture_depths_cuda;
	Camera *cameras_cuda;
	float4 *plane_hypotheses_cuda;
	curandState *rand_states_cuda;
	unsigned int *selected_views_cuda;
	short2 *neighbours_cuda;
	int *neighbours_map_cuda;
	uchar *weak_info_cuda;
	float *costs_cuda;
	PatchMatchParams *params;
	int2 debug_point;
	bool show_ncc_info;
	float4* fit_plane_hypotheses_cuda;
	int* label_cuda;
	short2 *label_boundary_cuda;
	uchar* weak_reliable_cuda;
	uchar *view_weight_cuda;
	short2 *weak_nearest_strong;
	uchar *edge_cuda;
	uchar *edge_low_res_cuda;
	short2 *edge_neigh_cuda;
	float *complex_cuda;
	int *radius_cuda;
#ifdef DEBUG_COST_LINE
	float *weak_ncc_cost_cuda;
#endif // DEBUG_COST_LINE

};

namespace idpe {
inline void check(cudaError_t rc, const char* op, const char* file, int line) {
    if (rc != cudaSuccess) {
        throw std::runtime_error(std::string(file) + ":" + std::to_string(line) + " " +
                                 op + " failed: " + cudaGetErrorString(rc));
    }
}
#define CUDA(call) ::idpe::check((call), #call, __FILE__, __LINE__)
template<class T> class Buffer {
    T* ptr_ = nullptr;
    size_t n_ = 0;
public:
    Buffer() = default;
    explicit Buffer(size_t n) { reset(n); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    Buffer(Buffer&& b) noexcept : ptr_(b.ptr_), n_(b.n_) { b.ptr_=nullptr; b.n_=0; }
    Buffer& operator=(Buffer&& b) noexcept {
        if (&b!=this) { std::swap(ptr_,b.ptr_); std::swap(n_,b.n_); }
        return *this;
    }
    ~Buffer() { if(ptr_) cudaFree(ptr_); }
    void reset(size_t n=0) {
        if(n == n_) return;
        if(ptr_) CUDA(cudaFree(ptr_));
        ptr_=nullptr; n_=0;
        if(n) CUDA(cudaMalloc(&ptr_,sizeof(T)*n));
        n_=n;
    }
    size_t size()const { return n_; }
    T* get()const { return ptr_; }
    void fill(int byte=0) { CUDA(cudaMemset(ptr_,byte,n_*sizeof(T))); }
    void upload(const T* from) { CUDA(cudaMemcpy(ptr_,from,n_*sizeof(T),cudaMemcpyHostToDevice)); }
    void read(T* to) const { CUDA(cudaMemcpy(to,ptr_,n_*sizeof(T),cudaMemcpyDeviceToHost)); }
    T scalar() const {
        T x;
        CUDA(cudaMemcpy(&x,ptr_,sizeof(T),cudaMemcpyDeviceToHost));
        return x;
    }
};
struct Maps {
    float4 *plane;  // XYZ normal in world coordinates + camera Z between visits.
    uchar *state;
    unsigned *views;
};
struct MapOwner {
    Buffer<float4> plane;
    Buffer<uchar> state;
    Buffer<unsigned> views;
    MapOwner() = default;
    explicit MapOwner(size_t n):plane(n),state(n),views(n){}
    Maps get() const {return {plane.get(),state.get(),views.get()};}
};
struct View {
    int id;
    Camera cam;
    std::vector<int> src;
    std::string jpeg,block;
};
namespace pictures { struct Pictures; }
struct FusionRule {
    float fraction=0,normal=1,sharpness=1,combine=0;
    bool valid(bool bound,bool ordered=true)const{
        if(!(fraction>=0 && fraction<=1 && normal>=.5f && normal<=3 &&
             sharpness>=.4f && sharpness<=4 && combine>=0 && combine<=1))return false;
        if(combine>0 && !bound)return false;
        return ordered || (fraction==0 && normal==1 && sharpness==1 && combine==0);
    }
};
struct Config {
    FusionRule rule;
    const pictures::Pictures* decoded=nullptr;
    int sight=0,sightGrid=5;
    bool byteLayers=false,halfImages=false,gpuJpeg=false,pruneFusion=false,boundFusion=false,plainWeak=false,pruneWeak=false,twin=false;
    bool profile=false;
    bool verify=false;
    int rayTeam=0;
    bool axis=false,panel=false,reuseProbe=false,expandRows=false,buckets=false;
    int cascade=0,compareProbe=0;
    bool scalar=false,halfProbe=false;
    bool team=true, layered=true, matrix=false,rows=false;
    bool streams=true, cooperative=true,coarseTeam=true;
    int resident=0,threads=8,compare=0,packed=0,writer=0,fence=0,parallelMin=0;
    unsigned long long seed=0;
    std::string capture,replay,dump,mapsIn,mapsOut;
};
namespace cloud {class Preparation;}
void fuse(const std::vector<View>& scene, std::vector<MapOwner>& maps,
          const std::string& filename,const Config& config,cloud::Preparation* file=nullptr);
}
