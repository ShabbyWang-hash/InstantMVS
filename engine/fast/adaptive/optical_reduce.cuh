// One tile has 128 tracks. Each live lane of the second phase accumulates
// one entry of the 11x12 augmented upper triangle, reusing the same rows.
namespace idpe::adaptive::epi {
__global__ void opticalTiles(const Row* rows,const optical::Gradient* optics,int count,
                             const Params* prior,optical::Information* out){
    int lane=threadIdx.x,pair=blockIdx.y,hold=blockIdx.z;
    int i=blockIdx.x*128+lane;
    int id=3*pair+hold;
    __shared__ float a[13][129];
    Row r{};
    if(i<count)r=rows[pair*count+i];
    bool present=r.fold && r.fold!=hold;
    int live=__syncthreads_count(present);
    if(!live){
        if(lane<optical::columns)out[id*gridDim.x+blockIdx.x].values[lane]=0;
        return;
    }
    optical::Gradient g{};
    float w=0;
    if(present){
        g=optics[pair*count+i];
        float d=r.residual(prior[id].q)+g.predict(prior[id].lens);
        w=1.f/(1.f+sqr(d/.45f));
    }
    #pragma unroll
    for(int k=0;k<6;k++)a[k][lane]=r.j[k];
    #pragma unroll
    for(int k=0;k<5;k++)a[6+k][lane]=g.j[k];
    a[11][lane]=-r.value;
    a[12][lane]=w;
    __syncthreads();
    if(lane>=optical::columns)return;
    int row=0,col=lane;
    while(col>=12-row){col-=12-row;row++;}
    col+=row;
    double value=0.;
    #pragma unroll 4
    for(int t=0;t<128;t++)value+=double(a[12][t])*double(a[row][t])*double(a[col][t]);
    out[id*gridDim.x+blockIdx.x].values[lane]=value;
}
__global__ void opticalSum(const optical::Information* tiles,int n,optical::Information* out){
    int lane=threadIdx.x,id=blockIdx.x;
    if(lane>=optical::columns)return;
    double v=0;
    for(int i=0;i<n;i++)v+=tiles[id*n+i].values[lane];
    out[id].values[lane]=v;
}
}
