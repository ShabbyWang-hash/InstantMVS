// Differential instrumentation for diagnostics. Disabled for benchmarking.
#pragma once
#include <iostream>
namespace idpe {
__global__ void diffProbe(const DataPassHelper* a,const DataPassHelper* b,unsigned* result) {
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=a->width*a->height) return;
    if(a->weak_info_cuda[i]!=b->weak_info_cuda[i]) atomicAdd(result,1u);
    float x=a->plane_hypotheses_cuda[i].w,y=b->plane_hypotheses_cuda[i].w;
    if(x!=y) atomicAdd(result+1,1u);
    if(fabsf(x-y)>1e-5f*fabsf(x)) atomicAdd(result+2,1u);
}
inline void verifyProbes(DataPassHelper* info,DataPassHelper d,int n,bool half) {
    Buffer<float4> other(n);
    Buffer<uchar> states(n);
    Buffer<DataPassHelper> control(1);
    Buffer<unsigned> diffs(3);
    diffs.fill();
    CUDA(cudaMemcpy(other.get(),d.plane_hypotheses_cuda,sizeof(float4)*n,cudaMemcpyDeviceToDevice));
    d.plane_hypotheses_cuda=other.get();d.weak_info_cuda=states.get();
    control.upload(&d);
    dim3 fb(16,16),fg((d.width+15)/16,(d.height+15)/16);
    DepthToWeak<<<fg,fb>>>(control.get());
    LocalRefine<<<fg,fb>>>(control.get());
    if(half)probeAndRefine<8,16><<<(n+7)/8,dim3(16,8)>>>(info);
    else probeAndRefine<4><<<(n+3)/4,dim3(32,4)>>>(info);
    diffProbe<<<(n+255)/256,256>>>(control.get(),info,diffs.get());
    unsigned h[3];diffs.read(h);
    std::cout<<"verify_probe "<<n<<" "<<h[0]<<" "<<h[1]<<" "<<h[2]<<std::endl;
}
// Compare factored and original reprojection + NCC on actual in-progress planes.
__global__ void diffSimilarity(const DataPassHelper* h,float4* out,int stride) {
    int i=(blockIdx.x*blockDim.x+threadIdx.x)*stride;
    int w=h->width;
    if(i>=w*h->height) return;
    int2 p=make_int2(i%w,i/w);
    int j=1+(i/stride)%(h->params->num_images-1);
    float4 a=h->plane_hypotheses_cuda[i];
    bool weak=h->weak_info_cuda[i]==WEAK;
    float old=weak ? ComputeBilateralNCCNew(p,j,a,h) : ComputeBilateralNCCOld(p,j,a,h);
    float alt=weak ? weakCost(p,j,a,h) : strongCost(p,j,a,h);
    float H[9];ComputeHomography(h->cameras_cuda[0],h->cameras_cuda[j],a,H);
    float2 x=ComputeCorrespondingPoint(H,p);
    float2 y=transform(effectivePlane(a,h->cameras_cuda[0]),g_pair[j]).at(p.x,p.y);
    out[i/stride]=make_float4(weak?1.f:0.f,old,alt,hypotf(x.x-y.x,x.y-y.y));
}
inline void verifySimilarity(DataPassHelper* info,int n) {
    constexpr int stride=227;
    int size=(n+stride-1)/stride;
    Buffer<float4> a(size);
    diffSimilarity<<<(size+255)/256,256>>>(info,a.get(),stride);
    std::vector<float4> ms(size);a.read(ms.data());
    for(int k=0;k<2;k++){
        double diff=0,px=0;
        int valid=0,big=0,skipped=0;
        for(auto r:ms) if(r.x==k) {
            if(!std::isfinite(r.w) || (r.y>=2 && r.z>=2)) { ++skipped; continue; }
            diff+=fabs(r.y-r.z);px+=r.w;
            big+=fabs(r.y-r.z)>.01;
            valid++;
        }
        std::cout<<"verify_warp "<<k<<" "<<valid<<" "<<skipped<<" "<<diff<<" "<<px<<" "<<big<<"\n";
    }
}
}
