// The full-size separable inverse transform, in four even and four odd
// combinations. The two passes have different rounding points. This integer
// matrix accounts for rounding in the common slow integer JPEG transform.
namespace entropy {
__device__ __constant__ u8 zigzag[64]={
     0, 1, 5, 6,14,15,27,28, 2, 4, 7,13,16,26,29,42,
     3, 8,12,17,25,30,41,43, 9,11,18,24,31,40,44,53,
    10,19,23,32,39,45,52,54,20,22,33,38,46,51,55,60,
    21,34,37,47,50,56,59,61,35,36,48,49,57,58,62,63
};
__device__ __constant__ u8 quant[128];

template<int shift>
__device__ __forceinline__ void inverse_line(int (&x)[8]){
    int a=8192*(x[0]+x[4])+(1<<(shift-1));
    int b=8192*(x[0]-x[4])+(1<<(shift-1));
    int p=10703*x[2]+4433*x[6];
    int q=4433*x[2]-10704*x[6];
    int u=11363*x[1]+9633*x[3]+6437*x[5]+2260*x[7];
    int v=9633*x[1]-2259*x[3]-11362*x[5]-6436*x[7];
    int w=6437*x[1]-11362*x[3]+2261*x[5]+9633*x[7];
    int t=2260*x[1]-6436*x[3]+9633*x[5]-11363*x[7];
    x[0]=(a+p+u)>>shift;x[7]=(a+p-u)>>shift;
    x[1]=(b+q+v)>>shift;x[6]=(b+q-v)>>shift;
    x[2]=(b-q+w)>>shift;x[5]=(b-q-w)>>shift;
    x[3]=(a-p+t)>>shift;x[4]=(a-p-t)>>shift;
}

__global__ void restore_dc(short* coeff,int units,u32* status){
    using Scan=cub::BlockScan<int,256>;
    __shared__ typename Scan::TempStorage temp;
    int component=blockIdx.y;long long offset=0;
    short* image=coeff+size_t(blockIdx.x)*units*384;
    int n=component==0?units*4:units;
    for(int base=0;base<n;base+=256){
        int i=base+threadIdx.x;
        int id=component==0?((i>>2)*6+(i&3)):i*6+3+component;
        int x=i<n?image[id*64]:0,local,total;
        Scan(temp).InclusiveSum(x,local,total);
        long long dc=local+offset;
        if(i<n){
            if(dc < -2048 || dc > 2048){atomicOr(status+1,2u);dc=0;}
            image[id*64]=short(dc);
        }
        offset+=total;
        __syncthreads();
    }
}
__device__ __forceinline__ u8 clipped(int x){return u8(min(255,max(0,x)));}

template<int group,bool planar=false>
__global__ void inverse(const short* coeff,u8* rgb,int width,int height,int pitch,int units){
    __shared__ int m[group*6][8][8];
    __shared__ u8 sample[group*6][64];
    int lane=threadIdx.x,slot=lane>>3,col=lane&7;
    int base=blockIdx.x*group;
    int id=base+slot/6;
    if(id<units){
        auto values=coeff+size_t(blockIdx.y)*units*384+(id*6+slot%6)*64;
        bool color=slot%6>=4;
        int x[8];
        #pragma unroll
        for(int y=0;y<8;++y){
            int p=zigzag[8*y+col];
            x[y]=max(-2048,min(2048,int(quant[p+64*color])*values[p]));
        }
        inverse_line<11>(x);
        #pragma unroll
        for(int y=0;y<8;++y)m[slot][y][col]=max(-16384,min(16383,x[y]));
    }
    __syncthreads();
    if(id<units){
        int x[8];
        #pragma unroll
        for(int i=0;i<8;++i)x[i]=m[slot][col][i];
        inverse_line<18>(x);
        #pragma unroll
        for(int i=0;i<8;++i)sample[slot][8*col+i]=clipped(x[i]+128);
    }
    __syncthreads();
    u8* image=planar?nullptr:rgb+size_t(blockIdx.y)*width*height*3;
    for(int i=lane;i<group*256;i+=group*48){
        int idx=base+(i/256);
        if(idx>=units)continue;
        int x=i&15,y=(i>>4)&15;
        int u=16*(idx%pitch)+x,v=16*(idx/pitch)+y;
        if(u>=width||v>=height)continue;
        int b=(i/256)*6;
        int lum=sample[b+2*(y/8)+x/8][8*(y&7)+(x&7)];
        int uv=(y/2)*8+x/2,cb=sample[b+4][uv]-128,cr=sample[b+5][uv]-128;
        if constexpr(planar){
            int cw=(width+1)/2,ch=(height+1)/2;
            auto planes=rgb+size_t(blockIdx.y)*(width*height+2*cw*ch);
            planes[v*width+u]=u8(lum);
            if(((x|y)&1)==0){
                auto chroma=planes+width*height+(v/2)*cw+u/2;
                chroma[0]=u8(cb+128);
                chroma[cw*ch]=u8(cr+128);
            }
            continue;
        }
        auto dest=image+3*(v*width+u);
        dest[0]=clipped(lum+((91881*cr+32768)>>16));
        dest[1]=clipped(lum+((-22554*cb-46802*cr+32768)>>16));
        dest[2]=clipped(lum+((116130*cb+32768)>>16));
    }
}
}
