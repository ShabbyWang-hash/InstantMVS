// Predict the return displacement analytically, without materializing the
// back-projected point. Source tangents are immutable during a reference visit.
#pragma once
namespace chart_cycle {
struct Table {
    const float4* maps[MAX_IMAGES];
    int mode;
    float sx,sy;
};
static __device__ __constant__ Table table;
struct Return {
    float d,b,s;
    __device__ __forceinline__ float operator()(float t) const {
        float z=t*d+(1.f-t)*b;
        return t>0 && z>0 ? fminf(3.f,fabsf(1.f-t)*s/z) : 3.f;
    }
};
__device__ __forceinline__ float intersect(float4 p,const Camera& c,int x,int y,float u,float v){
    // Plane normal in the source frame. Center the calculation on the
    // observed knot, then move the intersection to the continuous query.
    const float4 n=TransformNormal2RefCam(c,p);
    float a=n.x/c.K[0],b=n.y/c.K[4];
    float den=n.z+(u-c.K[2])*a+(v-c.K[5])*b;
    if(!(p.w>0 && fabsf(den)>.001f))return -1;
    return p.w*(1.f+((x-u)*a+(y-v)*b)/den);
}
__device__ __noinline__ float resolve(int mode,const float4* data,const Camera& c,float2 q,float z,Return cost){
    int x=__float2int_rd(q.x),y=__float2int_rd(q.y);
    float4 planes[4];float weight[4];float depth[4];
    int width=c.width,height=c.height;
    #pragma unroll
    for(int k=0;k<4;k++){
        int u=min(width-1,max(0,x+(k>>1))),v=min(height-1,max(0,y+(k&1)));
        planes[k]=data[u+v*width];
        weight[k]=(1.f-fabsf(q.x-u))*(1.f-fabsf(q.y-v));
        depth[k]=intersect(planes[k],c,u,v,q.x,q.y);
    }
    if(mode==6){
        float sum=0,inv=0;
        #pragma unroll
        for(int k=0;k<4;k++)if(planes[k].w>0) {
            sum+=weight[k];inv+=weight[k]/planes[k].w;
        }
        return inv>0?cost(sum/(z*inv)):3.f;
    }
    if(mode==4){
        idpe::lattice::Depth d[4];
        #pragma unroll
        for(int k=0;k<4;k++)d[k]={depth[k],0};
        int winner=idpe::lattice::select(d,2);
        return winner<0?3.f:cost(depth[winner]/z);
    }
    float first=3,second=3;
    #pragma unroll
    for(int k=0;k<4;k++){
        float val=cost(depth[k]/z);
        second=fminf(second,fmaxf(first,val));
        first=fminf(first,val);
    }
    return mode==5?first:second;
}
__device__ __forceinline__ float evaluate(const DataPassHelper* h,int index,int2 p,float d,float2 q,float z,const Camera& source){
    const int mode=table.mode;
    if(!(q.x>=-.5f && q.y>=-.5f && q.x<source.width-.5f && q.y<source.height-.5f && z>0 && d>0))return 3.f;
    int layer=h->layer_indices[index];
    auto src=table.maps[layer^(layer>>31)];
    auto e=g_pair[index].epipole;
    float dx=(e.x-p.x*e.z)*table.sx,dy=(e.y-p.y*e.z)*table.sy;
    Return cost{d,e.z,sqrtf(dx*dx+dy*dy)};
    if(mode>=4 && mode<=7)return resolve(mode,src,source,q,z,cost);
    bool floor=mode==1 || mode==8;
    int x=max(0,__float2int_rd(q.x+(floor?0.f:.5f)));
    int y=max(0,__float2int_rd(q.y+(floor?0.f:.5f)));
    auto sample=src[y*source.width+x];
    float predicted=mode<=2?sample.w:intersect(sample,source,x,y,q.x,q.y);
    return cost(predicted/z);
}
}
