// A block owns four rays. Give each warp a single camera across four
// eight-lane groups, then return the results to the warp that owns each
// ray. All source probabilities and proposal ties retain their order.
#pragma once
namespace idpe {
struct Exchange {
    // 8 words of padding place successive rays on distinct bank groups
    // during both the 8-lane stores and the 32-lane reads.
    float table[4][136];
    int enabled[4];
    template<class E>
    __device__ __forceinline__ void fill(const MatrixLane& m,int group,const E* support,
                                         DataPassHelper* h,int count,float* result){
        static_assert(sizeof(E)/sizeof(float)%16==8);
        auto& ev=support[m.col];
        bool use=enabled[m.col]!=0;
        int pos=-1;
        if(use){
            auto& q=ev.patch[m.row+1];
            if(q.x>=0){
                int k=q.x+q.y*h->width;
                if(h->weak_info_cuda[k]==STRONG)pos=k;
            }
        }
        unsigned peers=__match_any_sync(0xffffffffu,pos)&(255u<<(8*m.col));
        int lead=__ffs(peers)-1;
        bool live=pos>=0 && m.lane==lead;
        float4 p=live?h->plane_hypotheses_cuda[pos]:float4{};
        // At a fixed t, every active lane samples the same source image.
        #pragma unroll 1
        for(int t=0;t<4;t++){
            int j=group+4*t;
            float value=0;
            if(j<count && live)value=ev.score(j+1,p,h);
            value=__shfl_sync(~0u,value,lead);
            if(!j && !m.row && pos<0)value=2.f;
            table[m.col][j*8+m.row]=value;
        }
        __syncthreads();
        #pragma unroll
        for(int t=0;t<4;t++)result[t]=table[group][m.lane+t*32];
    }
};
}
