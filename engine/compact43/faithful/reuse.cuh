// Structural evidence for caching hypotheses. Diagnostic replays only.
#pragma once
namespace idpe::reuse {
__device__ __forceinline__ bool same(float4 a,float4 b){
    return a.x==b.x && a.y==b.y && a.z==b.z && a.w==b.w;
}
__device__ __forceinline__ void increment(unsigned* count,bool value){
    unsigned active=__activemask(),v=__ballot_sync(active,value);
    if(v && (threadIdx.x&31)==__ffs(v)-1)atomicAdd(count,__popc(v));
}
__global__ void groups(const DataPassHelper* dp,const float4* prev,const unsigned* bits,
                       const int* radius,unsigned* count,bool havePrevious) {
    const auto& d=*dp;
    int i=blockIdx.x*blockDim.x+threadIdx.x,w=d.width;
    if(i>=w*d.height)return;
    bool weak=d.weak_info_cuda[i]==WEAK;
    bool stable=havePrevious && same(prev[i],d.plane_hypotheses_cuda[i]);
    increment(count,weak);increment(count+1,!weak);
    increment(count+2,weak && stable);
    increment(count+3,!weak && stable);
    if(!weak)return;
    int anchors[8],n=0,u=0,steady=0;
    bool all=havePrevious;
    const auto* entry=d.neighbours_cuda+i*9+1;
    #pragma unroll
    for(int j=0;j<8;j++){
        auto q=entry[j];
        int a=q.x<0 || q.y<0?-1:q.y*w+q.x;
        if(a>=0 && d.weak_info_cuda[a]!=STRONG)a=-1;
        anchors[j]=a;
        if(a<0)continue;
        n++;
        bool distinct=true;
        #pragma unroll
        for(int k=0;k<j;k++)if(anchors[k]==a)distinct=false;
        if(distinct)u++;
        if(havePrevious && same(prev[a],d.plane_hypotheses_cuda[a]))steady++;
        if(havePrevious && bits[a]!=d.selected_views_cuda[a])all=false;
    }
    const auto fit=d.fit_plane_hypotheses_cuda[i];
    bool unchangedRadius=havePrevious && d.radius_cuda[i]==radius[i];
    bool noFit=fit.x==0 && fit.y==0 && fit.z==0;
    increment(count+4,noFit);increment(count+5,d.radius_cuda[i]==0);
    increment(count+6,d.radius_cuda[i]==5);increment(count+7,unchangedRadius);
    increment(count+8,all && unchangedRadius && steady==n && n);
    increment(count+9,steady==n && n);
    increment(count+10,all && unchangedRadius && n);
    increment(count+11,havePrevious && steady>=n/2 && n);
    #pragma unroll
    for(int j=0;j<=8;j++){
        increment(count+12+j,n==j);
        increment(count+21+j,u==j);
        increment(count+30+j,steady==j);
    }
}
struct Sample {int key[8],gray;};
constexpr int side=32,tilesX=14,tilesY=12;
__global__ void extract(const DataPassHelper* dp,Sample* out){
    const auto& d=*dp;
    int t=blockIdx.x;
    int ox=(d.width-side)*(2*(t%tilesX)+1)/(2*tilesX);
    int oy=(d.height-side)*(2*(t/tilesX)+1)/(2*tilesY);
    for(int j=threadIdx.x;j<side*side;j+=blockDim.x){
        int x=ox+j%side,y=oy+j/side,i=x+y*d.width;
        Sample z;
        z.gray=__float2int_rn(tex2D<float>(g_pair[0].image,x+.5f,y+.5f));
        for(int k=0;k<8;k++){
            int id=-1;
            if(d.weak_info_cuda[i]==WEAK){
                short2 q=d.neighbours_cuda[9*i+k+1];
                if(q.x>=0 && q.y>=0)id=q.y*d.width+q.x;
                if(id>=0 && d.weak_info_cuda[id]!=STRONG)id=-1;
            }
            z.key[k]=id;
        }
        out[t*side*side+j]=z;
    }
}
struct Probe {
    Buffer<float4> last;
    Buffer<unsigned> old;
    Buffer<int> radius;
    void shape(const DataPassHelper* dh) {
        constexpr int count=tilesX*tilesY*side*side;
        std::vector<Sample> items(count);
        Buffer<Sample> buffer(count);
        extract<<<tilesX*tilesY,256>>>(dh,buffer.get());
        buffer.read(items.data());
        using U=unsigned long long;
        U total=0,unique=0,withoutCenter=0,proposal=0,dedup=0;
        #pragma omp parallel for num_threads(6) reduction(+:total,unique,withoutCenter,proposal,dedup)
        for(int t=0;t<tilesX*tilesY;t++){
            std::vector<U> pairs;
            std::vector<unsigned> plane;
            for(int i=t*side*side;i<(t+1)*side*side;i++) {
                auto& q=items[i];
                for(int a:q.key)if(a>=0){
                    plane.push_back(a);
                    for(int b:q.key)if(b>=0){
                        U p=(U(a)<<27)|unsigned(b);
                        pairs.push_back((p<<8)|unsigned(q.gray));
                    }
                }
            }
            proposal+=plane.size();total+=pairs.size();
            std::sort(plane.begin(),plane.end());std::sort(pairs.begin(),pairs.end());
            dedup+=std::unique(plane.begin(),plane.end())-plane.begin();
            pairs.erase(std::unique(pairs.begin(),pairs.end()),pairs.end());
            unique+=pairs.size();
            for(auto& p:pairs)p>>=8;
            withoutCenter+=std::unique(pairs.begin(),pairs.end())-pairs.begin();
        }
        std::cout<<"spatial pixels="<<count<<" tile="<<side<<" proposals="<<proposal<<" anchors="<<dedup
                 <<" remote_pairs="<<total<<" keys_with_luma="<<unique<<" keys_without_luma="<<withoutCenter<<std::endl;
    }
    void record(const DataPassHelper& d,const DataPassHelper* dh,int iter){
        int n=d.width*d.height;
        if(!iter){
            if(d.width>=side && d.height>=side)shape(dh);
            last.reset(n);old.reset(n);radius.reset(n);
        }
        Buffer<unsigned> count(39);count.fill();
        groups<<<(n+255)/256,256>>>(dh,last.get(),old.get(),radius.get(),count.get(),iter>0);
        unsigned v[39];count.read(v);
        std::cout<<"reuse iteration="<<iter;
        const char* names[]={"weak","other","same_weak","same_other","no_fit","zero_radius",
                  "five_radius","same_radius","whole_matrix","all_planes","fixed_support","half_planes"};
        for(int i=0;i<12;i++)std::cout<<" "<<names[i]<<"="<<v[i];
        for(int j=0;j<3;j++){
            std::cout<<" "<<(j==0?"valid":j==1?"distinct":"unchanged")<<"=";
            for(int k=0;k<9;k++)std::cout<<(k?",":"")<<v[12+j*9+k];
        }
        std::cout<<std::endl;
        CUDA(cudaMemcpy(last.get(),d.plane_hypotheses_cuda,n*sizeof(float4),cudaMemcpyDeviceToDevice));
        CUDA(cudaMemcpy(old.get(),d.selected_views_cuda,n*sizeof(unsigned),cudaMemcpyDeviceToDevice));
        CUDA(cudaMemcpy(radius.get(),d.radius_cuda,n*sizeof(int),cudaMemcpyDeviceToDevice));
    }
};
}
