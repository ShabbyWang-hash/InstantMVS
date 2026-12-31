#pragma once
// Every repeat starts with the same filtered plane buffer. The weak labels
// are pure outputs in this phase. Compare all their bytes and all depth bits.
namespace idpe::cascade {
__global__ void compare(const float4* a,const float4* b,const uchar* x,const uchar* y,int n,unsigned* count){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    if(__float_as_uint(a[i].w)!=__float_as_uint(b[i].w))atomicAdd(count,1u);
    if(x[i]!=y[i])atomicAdd(count+1,1u);
}
inline void measure(DataPassHelper d,int n,int reps){
    Buffer<float4> planes(n);
    Buffer<uchar> states(n);
    Buffer<DataPassHelper> helper(1);
    Buffer<unsigned> counts(2);
    const auto* input=d.plane_hypotheses_cuda;
    auto run=[&](int mode,int times){
        d.plane_hypotheses_cuda=planes.get();
        d.weak_info_cuda=states.get();
        helper.upload(&d);
        cudaEvent_t a,b;
        CUDA(cudaEventCreate(&a));CUDA(cudaEventCreate(&b));
        std::vector<float> t;
        for(int j=0;j<=times;j++){
            CUDA(cudaMemcpy(planes.get(),input,n*sizeof(float4),cudaMemcpyDeviceToDevice));
            CUDA(cudaEventRecord(a));
            launch(helper.get(),n,mode,mode==-1);
            CUDA(cudaEventRecord(b));CUDA(cudaEventSynchronize(b));
            float v=0;CUDA(cudaEventElapsedTime(&v,a,b));if(j)t.push_back(v);
        }
        std::sort(t.begin(),t.end());
        CUDA(cudaEventDestroy(a));CUDA(cudaEventDestroy(b));
        return t;
    };
    Buffer<float4> ref(n);
    Buffer<uchar> labels(n);
    for(int i:{0,-1,1,2,3,4,5,6,7,8}){
        auto t=run(i,reps);
        if(!i){
            CUDA(cudaMemcpy(ref.get(),planes.get(),n*sizeof(float4),cudaMemcpyDeviceToDevice));
            CUDA(cudaMemcpy(labels.get(),states.get(),n,cudaMemcpyDeviceToDevice));
        }
        counts.fill();
        compare<<<(n+255)/256,256>>>(planes.get(),ref.get(),states.get(),labels.get(),n,counts.get());
        unsigned q[2];counts.read(q);
        std::cout<<"probe_check mode="<<i<<" n="<<n<<" repetitions="<<reps<<" median_ms="<<t[reps/2]
                 <<" min_ms="<<t.front()<<" max_ms="<<t.back()<<" depth="<<q[0]<<" state="<<q[1]<<std::endl;
    }
}
}
