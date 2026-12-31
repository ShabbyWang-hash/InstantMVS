// Included after the peak grid is defined. One warp handles the common
// patch chart. Every lane holds one of the 32 non-corner stencil samples.
#pragma once
namespace idpe::adaptive::mutual {
constexpr int views=5;
constexpr int edges=views*(views-1)/2;
struct Footprints {
    cudaTextureObject_t image[3];
    int coarse;
    GD int spacing(int level)const{return level==0?1:level==1?4:coarse;}
    GD float gray(int level,int view,float x,float y)const {
        float a=1.f/spacing(level);
        return tex2DLayered<float>(image[level],(x+.5f)*a,(y+.5f)*a,view);
    }
};
struct Members {
    int slot[views-1];
    float mass[views];
    float pitch;
    GD bool choose(Ray r,float4 p,Field input,Settings s){
        int lane=threadIdx.x;
        auto& l=r.lens();
        if(!legal(r,p))return false;
        auto normal=l.toWorld(r.x,r.y,p);
        float3 n=vec(normal.x,normal.y,normal.z);
        auto ref=l.dir(r.x,r.y);
        float cosine=-dot3(ref,n)*rsqrtf(dot3(ref,ref));
        if(!(cosine>.04f))return false;
        float quality=0,lever=0;
        if(lane<min(l.count,s.peakViews)){
            const auto& link=r.node().link[lane];
            Warp w(r,p,link);
            if(w.valid(r.g)){
                auto uv=pixel(w.h);
                int x=clipped(__float2int_rn(uv.x),r.g.w),y=clipped(__float2int_rn(uv.y),r.g.h);
                auto q=move(input.plane[r.g.at(link.other,x,y)],uv.x-x,uv.y-y);
                float error=(q.x*w.h.z-p.x)/p.x;
                float sensitivity=link.sensitivity(w.h);
                auto d=r.g.nodes[link.other].lens.dir(uv.x,uv.y);
                float facing=-dot3(n,d)*rsqrtf(dot3(d,d));
                if(fabsf(error)<.03f && sensitivity*p.x>18.f && facing>.04f){
                    float ratio=facing/(cosine*w.h.z);
                    float trust=.15f+.85f/(1.f+sqr(error/.004f));
                    quality=clip(ratio,.05f,4.f)*trust;
                    lever=sensitivity;
                }
            }
        }
        // The low bits break ties by source order. No camera identity or
        // orientation label influences selection. Reuse this list at all depths.
        unsigned key=quality>0?(__float_as_uint(quality)&~31u)|(31u-lane):0u;
        float maxLever=0;
        mass[0]=1.f;
        #pragma unroll
        for(int k=0;k<views-1;k++){
            unsigned best=__reduce_max_sync(0xffffffffu,key);
            int src=31-(best&31u);
            slot[k]=best?src:-1;
            float weight=__shfl_sync(0xffffffffu,quality,src);
            float slope=__shfl_sync(0xffffffffu,lever,src);
            mass[k+1]=best?sqrtf(weight):0.f;
            if(best)maxLever=fmaxf(maxLever,slope);
            if(lane==src)key=0;
        }
        if(!maxLever)return false;
        pitch=fminf(p.x*.012f,s.peakPitch/maxLever);
        return true;
    }
};
GD float normalized(float signal,float w){
    float d=signal-peak::sum32(signal*w);
    float v=peak::sum32(d*d*w);
    return d*sqrtf(w)*rsqrtf(fmaxf(v,1.e-5f));
}
GD float similarity(Ray r,float4 p,const Members& chosen,Footprints pyramid,
                    int dx,int dy,float center,float radius,float beta,bool joint){
    float cov[edges]{};
    bool good[views];
    good[0]=true;
    #pragma unroll
    for(int k=0;k<views-1;k++)good[k+1]=chosen.slot[k]>=0;
    #pragma unroll 1
    for(int level=0;level<3;level++){
        int scale=pyramid.spacing(level),x=r.x+dx*scale,y=r.y+dy*scale;
        float rho=p.x+(dx*p.y+dy*p.z)*scale;
        float source=pyramid.gray(level,r.ref,x,y);
        float w=__expf(-.02f*radius-fabsf(source-center)*(1.f/18));
        w/=fmaxf(1.e-12f,peak::sum32(w));
        float signal[views];
        signal[0]=normalized(source,w);
        #pragma unroll
        for(int k=0;k<views-1;k++){
            float sample=0;
            if(good[k+1]){
                const auto& link=r.node().link[chosen.slot[k]];
                auto pos=link.project(x,y,rho);
                // All lanes must use the same active subset. A rejected
                // chart cannot gain by dropping a difficult view.
                if(!__all_sync(0xffffffffu,r.g.contains(pos) && rho>0))return 0;
                auto uv=pixel(pos);
                sample=pyramid.gray(level,link.other,uv.x,uv.y);
            }
            signal[k+1]=normalized(sample,w);
        }
        int index=0;
        #pragma unroll
        for(int i=0;i<views-1;i++)
            #pragma unroll
            for(int j=i+1;j<views;j++)cov[index++]+=signal[i]*signal[j];
    }
    Votes score;
    int index=0;
    #pragma unroll
    for(int i=0;i<views-1;i++){
        #pragma unroll
        for(int j=i+1;j<views;j++){
            float r=peak::sum32(cov[index++])*(1.f/3.f);
            score.add(i,r,chosen.mass[i]*chosen.mass[j],beta,joint);
        }
    }
    return score.result(beta,joint);
}
__global__ void estimateField(Geometry g,Field input,peak::Grid grid,Settings s,Footprints pyramid){
    int u=4*blockIdx.x+threadIdx.y,v=blockIdx.y,ref=blockIdx.z;
    if(u>=grid.w)return;
    int k=grid.id(u,v,ref);
    int x=u*grid.step+grid.offset,y=v*grid.step+grid.offset;
    int border=5*pyramid.coarse+1;
    if(!threadIdx.x){grid.plane[k]={};grid.weight[k]=0;}
    if(x<border || x>=g.w-border || y<border || y>=g.h-border)return;
    Ray r{g,x,y,ref};
    auto p=input.plane[r.id()];
    Members group;
    if(!group.choose(r,p,input,s))return;
    int lane=threadIdx.x,t=lane+1+(lane>=4)+(lane>=28);
    int dx=2*(t%6)-5,dy=2*(t/6)-5;
    float center=r.gray(),radius=sqrtf(float(dx*dx+dy*dy));
    float scores[5];
    #pragma unroll 1
    for(int z=0;z<5;z++){
        float a=p.x+(z-2)*group.pitch,ratio=a/p.x;
        auto q=make_float4(a,p.y*ratio,p.z*ratio,0);
        scores[z]=similarity(r,q,group,pyramid,dx,dy,center,radius,s.peakBeta,s.peaks!=5);
    }
    if(lane)return;
    // Incomplete charts, e.g. where the extent straddles a frame edge,
    // must not create a spurious isolated maximum at the central depth.
    for(float v:scores)if(!(v>0))return;
    auto peak=estimate(scores,s.peakPrior,s.peakBeta);
    p.w=peak.delta*group.pitch;
    grid.plane[k]=p;
    grid.weight[k]=peak.weight;
}
}
