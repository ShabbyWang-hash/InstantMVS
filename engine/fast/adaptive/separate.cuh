// Robustify each individual (scale, pair) residual before pooling.
// One chart uses one warp. Reference luminance, weight and standardized
// values are shared over all depth proposals at the same scale.
#pragma once
namespace idpe::adaptive::mutual {
template<bool pairwise>
GD float voteLevel(const float (&v)[views],const Members& group,float beta){
    Votes score;
    #pragma unroll
    for(int i=0;i<(pairwise?views-1:1);i++){
        #pragma unroll
        for(int j=i+1;j<views;j++){
            if(group.mass[i]*group.mass[j]>0.f){
                float corr=peak::sum32(v[i]*v[j]);
                score.add(i,corr,group.mass[i]*group.mass[j],beta,true);
            }
        }
    }
    return score.result(beta,true);
}
template<bool pairwise>
GD bool evaluateLevels(Ray r,const Members& group,Footprints pyramid,
    const float4* const planes,int count,float beta,float* estimates){
    int lane=threadIdx.x,t=lane+1+(lane>=4)+(lane>=28);
    int dx=2*(t%6)-5,dy=2*(t/6)-5;
    float center=r.gray(),radius=sqrtf(float(dx*dx+dy*dy));
    for(int z=0;z<count;z++)estimates[z]=0.f;
    #pragma unroll 1
    for(int level=0;level<3;level++){
        float scale=pyramid.spacing(level);
        float x=r.x+dx*scale,y=r.y+dy*scale;
        float observed=pyramid.gray(level,r.ref,x,y);
        float w=__expf(-.02f*radius-fabsf(observed-center)*(1.f/18));
        w/=fmaxf(1.e-12f,peak::sum32(w));
        float ref=normalized(observed,w);
        #pragma unroll
        for(int z=0;z<count;z++){
            auto q=planes[z];
            float rho=q.x+(dx*q.y+dy*q.z)*scale;
            float v[views]={ref};
            #pragma unroll
            for(int i=0;i<views-1;i++){
                if(group.slot[i]<0)break;
                auto& link=r.node().link[group.slot[i]];
                auto h=link.project(x,y,rho);
                if(!__all_sync(0xffffffffu,r.g.contains(h) && rho>0))return false;
                auto uv=pixel(h);
                v[i+1]=normalized(pyramid.gray(level,link.other,uv.x,uv.y),w);
            }
            estimates[z]+=voteLevel<pairwise>(v,group,beta)*(1.f/3.f);
        }
    }
    return true;
}
template<bool pairwise>
__global__ void separate(Geometry g,Field input,peak::Grid grid,Settings s,Footprints pyramid){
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
    float scores[5];
    float4 planes[5];
    #pragma unroll
    for(int z=0;z<5;z++){
        float a=p.x+(z-2)*group.pitch,ratio=a/p.x;
        planes[z]=make_float4(a,p.y*ratio,p.z*ratio,0);
    }
    if(!evaluateLevels<pairwise>(r,group,pyramid,planes,5,s.peakBeta,scores))return;
    if(threadIdx.x)return;
    auto peak=estimate(scores,s.peakPrior,s.peakBeta);
    p.w=peak.delta*group.pitch;
    grid.plane[k]=p;
    grid.weight[k]=peak.weight;
}
}
