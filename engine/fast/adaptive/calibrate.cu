// Estimate small relative-pose corrections from the current DPE field.
// All observations are made on original-resolution image pairs. A model
// must predict lower cross-track error on both held-out image partitions.
#include "ncc.cuh"
#include "epipolar.h"
#include "optical_graph.h"
#include "optics.cuh"
namespace idpe::adaptive {
namespace epi {
constexpr unsigned all=0xffffffff;
template<class T> GD T sum(T v){
    #pragma unroll
    for(int i=1;i<=16;i*=2)v+=__shfl_xor_sync(all,v,i);
    return v;
}
GD float average(float v){return sum(v)*(1.f/32.f);}
GD Row match(Geometry g,Geometry native,Field field,int pair,int x,int y,Settings s,optical::Gradient* gradient){
    int ref=pair/s.calibrateViews,slot=pair%s.calibrateViews;
    Ray r{native,x,y,ref};
    if(slot>=r.lens().count || x<13 || y<13 || x+14>=native.w || y+14>=native.h)return {};
    float scale=float(1<<g.step);
    float u=(x+.5f)/scale-.5f,v=(y+.5f)/scale-.5f;
    int i=clipped(__float2int_rn(u),g.w),j=clipped(__float2int_rn(v),g.h);
    auto p=move(field.plane[g.at(ref,i,j)],u-i,v-j);
    p.y/=scale;p.z/=scale;
    if(!legal(r,p))return {};
    auto& link=r.node().link[slot];
    int view=link.other;
    Warp H(r,p,link);
    if(!H.valid(native))return {};
    auto center=pixel(H.h);
    if(center.x<20 || center.y<20 || center.x+20>=native.w || center.y+20>=native.h)return {};
    float tx=(center.x+.5f)/scale-.5f,ty=(center.y+.5f)/scale-.5f;
    int a=clipped(__float2int_rn(tx),g.w),b=clipped(__float2int_rn(ty),g.h);
    float peer=move(field.plane[g.at(view,a,b)],tx-a,ty-b).x;
    if(!(fabsf(peer*H.h.z-p.x)<.015f*p.x))return {};
    // One 6x6 patch per warp, leaving out four corners.
    int t=threadIdx.x;
    int k=t+1+(t>=4)+(t>=28);
    int dx=(2*(k%6)-5)*2,dy=(2*(k/6)-5)*2;
    float z=native.gray(ref,x+dx,y+dy);
    z-=average(z);
    float dev=sqrtf(average(z*z));
    if(!(dev>2.25f))return {};
    z/=dev;
    auto h=H.at(dx,dy);
    if(!__all_sync(all,native.contains(h)))return {};
    auto uv=pixel(h);
    float qx=0,qy=0;
    #pragma unroll 1
    for(int it=0;it<5;it++){
        float sx=uv.x+qx,sy=uv.y+qy;
        float m=native.gray(view,sx,sy);
        float gx=.5f*(native.gray(view,sx+1,sy)-native.gray(view,sx-1,sy));
        float gy=.5f*(native.gray(view,sx,sy+1)-native.gray(view,sx,sy-1));
        m-=average(m);
        float sigma=sqrtf(average(m*m));
        if(!(sigma>1.5f))return {};
        m/=sigma;
        float ncc=average(z*m);
        // Project out gain and bias. An aperture containing only a single
        // edge does not independently constrain the two shift components.
        gx-=average(gx);gy-=average(gy);
        float ax=average(gx*m),ay=average(gy*m);
        float xx=average(gx*gx)-ax*ax,xy=average(gx*gy)-ax*ay,yy=average(gy*gy)-ay*ay;
        float bx=sigma*(average(gx*z)-ncc*ax),by=sigma*(average(gy*z)-ncc*ay);
        float small=.5f*(xx+yy-sqrtf(sqr(xx-yy)+4*xy*xy));
        xx+=.08f;yy+=.08f;
        float det=xx*yy-xy*xy;
        if(!(det>0))return {};
        float du=(yy*bx-xy*by)/det,dv=(xx*by-xy*bx)/det;
        float norm=sqrtf(du*du+dv*dv);
        float factor=1.f/fmaxf(norm,1.f);
        qx+=factor*du;qy+=factor*dv;
        if(it==4 && (!(ncc>.74f && small>.42f && sigma>2.25f && norm<.25f) || sqr(qx)+sqr(qy)>=sqr(3.8f)))return {};
    }
    auto& B=native.nodes[view].lens;
    auto ray=unpack(B,link.project(x,y,0));
    auto res=unpack(B,vec(center.x+qx,center.y+qy,1));
    int split=(x/384+y/384)&1;
    if(s.network>0 && ref>view)
        split=(int(center.x+qx)/384+int(center.y+qy)/384)&1;
    auto d=observation(ray,res,unpack(B,link.shift),B,s.calibrate==1,split);
    if(gradient && !t){
        auto xray=unpack(r.lens(),vec(x,y,1));
        *gradient=optical::derive(r.lens(),B,xray,ray,res,unpack(B,link.shift));
    }
    return fabsf(d.value)<=4.f?d:Row{};
}
__global__ void collect(Geometry g,Geometry native,Field field,Settings s,int cols,int count,Row* rows,optical::Gradient* optics){
    int idx=blockIdx.x*4+threadIdx.y;
    int pair=blockIdx.y;
    if(idx>=count)return;
    int stride=s.calibrateStride;
    int x=idx%cols*stride+stride/2,y=idx/cols*stride+stride/2;
    auto row=match(g,native,field,pair,x,y,s,optics?optics+pair*count+idx:nullptr);
    if(!threadIdx.x)rows[pair*count+idx]=row;
}
struct Params {float q[6];float lens[5];};
}
}
#include "optical_reduce.cuh"
namespace idpe::adaptive {
namespace epi {
__global__ void solve(const Row* rows,int count,Params* solution,Equations* blocks){
    int id=blockIdx.x;
    int lane=threadIdx.x&31,warp=threadIdx.x>>5;
    int fold=blockIdx.y; // zero fits all observations, 1 and 2 exclude a fold
    __shared__ double partial[4][27];
    __shared__ Equations block;
    __shared__ Params p;
    if(!threadIdx.x)p=Params{};
    __syncthreads();
    #pragma unroll 1
    for(int step=0;step<6;step++){
        Equations work{};
        float sigma=step==0?2.f:step==1?1.f:step==2?.7f:step==3?.5f:.45f;
        #pragma unroll 1
        for(int i=threadIdx.x;i<count;i+=128){
            auto r=rows[id*count+i];
            if(r.fold && r.fold!=fold)work.add(r,p.q,sigma);
        }
        #pragma unroll
        for(int i=0;i<27;i++){
            double z=sum(work.v[i]);
            if(!lane)partial[warp][i]=z;
        }
        __syncthreads();
        if(threadIdx.x<27){
            double a=0;
            #pragma unroll
            for(int k=0;k<4;k++)a+=partial[k][lane];
            block.v[lane]=a;
        }
        __syncthreads();
        if(!threadIdx.x && !block.solve(p.q))p=Params{};
        __syncthreads();
    }
    if(!threadIdx.x){
        solution[3*id+fold]=p;
        if(blocks)blocks[3*id+fold]=block;
    }
}
__global__ void validate(const Row* rows,int count,const Params* solution,Model* estimates,Settings s,const optical::Gradient* optics=nullptr){
    constexpr int warps=4;
    int id=blockIdx.x,lane=threadIdx.x&31,warp=threadIdx.x>>5;
    __shared__ float partial[warps][6];
    float scores[6]={};
    for(int i=threadIdx.x;i<count;i+=128){
        auto r=rows[id*count+i];
        if(!r.fold)continue;
        int k=int(r.fold)-1;
        const auto& sol=solution[3*id+k+1];
        float e=fabsf(r.residual(sol.q)+(optics?optics[id*count+i].predict(sol.lens):0.f));
        scores[k]+=1;
        scores[k+2]+=fminf(1.f,fabsf(r.value));
        scores[k+4]+=fminf(1.f,e);
    }
    #pragma unroll
    for(int i=0;i<6;i++){
        float v=sum(scores[i]);
        if(!lane)partial[warp][i]=v;
    }
    __syncthreads();
    if(threadIdx.x)return;
    for(int i=0;i<6;i++){
        scores[i]=0;
        for(int k=0;k<warps;k++)scores[i]+=partial[k][i];
    }
    auto& q=solution[3*id].q;
    Model m{};
    m.w=scale3(vec(q[0],q[1],q[2]),angleScale);
    m.delta=scale3(vec(q[3],q[4],q[5]),shiftScale);
    m.valid=mag(m.w)<.002f && mag(m.delta)<.006f;
    for(int k=0;k<2;k++){
        m.count[k]=int(scores[k]);
        m.before[k]=scores[k+2]/fmaxf(1,scores[k]);
        m.after[k]=scores[k+4]/fmaxf(1,scores[k]);
        if(m.count[k]<s.calibrateMin || !(m.after[k]+s.calibrateGain<m.before[k]))m.valid=false;
    }
    estimates[id]=m;
}
__global__ void retarget(Geometry g,Field field,const Node* previous,float mix){
    auto r=threadRay(g);
    if(!g.in(r.x,r.y))return;
    int i=r.id();
    auto p=field.plane[i];
    unsigned mask=field.views[i];
    Transfer change;
    while(mask){
        int k=__ffs(mask)-1;mask&=mask-1;
        if(k>=r.lens().count)continue;
        auto a=previous[r.ref].link[k].project(r.x,r.y,p.x);
        auto& link=r.node().link[k];
        auto b=link.project(r.x,r.y,p.x);
        if(!g.contains(a)||!g.contains(b))continue;
        change.add(pixel(a),b,link.shift);
    }
    float rho=change.depth(p.x,mix);
    if(r.lens().inside(rho) && p.x>0 && rho!=p.x){
        p.y*=rho/p.x;p.z*=rho/p.x;p.x=rho;
        if(legal(r,p))field.plane[i]=p;
    }
}
// One immutable field for the whole read phase. Even two reciprocal
// correspondences see the original peer depth. Views with no estimated
// correction contribute zero shift and keep their triangulation weight.
template<int mode>
__global__ void propose(Geometry g,Field field,const Node* changed,Settings s,float* proposal,const unsigned* valid,optical::Coeff opticalField){
    auto r=threadRay(g);
    if(!g.in(r.x,r.y))return;
    int i=r.id();
    auto p=field.plane[i];
    unsigned mask=mode==6?((1u<<min(r.lens().count,s.calibrateViews))-1u):field.views[i];
    Transfer delta;
    while(mask){
        int k=__ffs(mask)-1;mask&=mask-1;
        if(k>=r.lens().count)continue;
        const auto& old=r.node().link[k];
        auto a=old.project(r.x,r.y,p.x);
        if(!g.contains(a))continue;
        auto target=pixel(a);
        if(mode>=5){
            int x=clipped(__float2int_rn(target.x),g.w),y=clipped(__float2int_rn(target.y),g.h);
            auto peer=move(field.plane[g.at(old.other,x,y)],target.x-x,target.y-y);
            if(!(fabsf(peer.x*a.z-p.x)<.009f*p.x))continue;
        }
        auto& link=changed[r.ref].link[k];
        auto& lens=g.nodes[old.other].lens;
        float2 base=make_float2(r.x,r.y);
        if(valid && (valid[r.ref]&(1u<<k))){
            base=optical::adjust(r.lens(),base,opticalField);
            target=optical::adjust(lens,target,opticalField);
        }
        auto b=link.project(base.x,base.y,p.x);
        if(!g.contains(b))continue;
        float w=parallax(unpack(lens,old.project(r.x,r.y,0)),unpack(lens,old.shift),p.x,s.calibrateRange);
        delta.add(target,b,link.shift,w);
    }
    proposal[i]=delta.depth(p.x,s.calibrateTransfer);
}
__global__ void accept(Geometry g,Field field,const float* proposal){
    auto r=threadRay(g);
    if(!g.in(r.x,r.y))return;
    int i=r.id();
    auto p=field.plane[i];
    float rho=proposal[i];
    if(r.lens().inside(rho) && p.x>0 && rho!=p.x){
        p.y*=rho/p.x;p.z*=rho/p.x;p.x=rho;
        if(legal(r,p))field.plane[i]=p;
    }
}
// Each link contributes its final robust 6x6 normal equations. Couple them
// before held-out validation, independently in each of the three fits.
// No image or per-observation row travels back to the CPU.
optical::Coeff combineGraph(const std::vector<View>& scene,Buffer<Params>& params,
                  Buffer<Equations>& statistics,Settings s,const Row* rows,
                  const optical::Gradient* optics,int count){
    namespace pg=pose_graph;
    int n=int(scene.size()),nv=s.calibrateViews;
    auto nodes=graph(scene,1);
    std::vector<double> lengths;
    for(const auto& node:nodes)for(int k=0;k<std::min(nv,node.lens.count);k++){
        auto link=node.link[k];
        float d=mag(unpack(nodes[link.other].lens,link.shift));
        if(d>1.e-7f)lengths.push_back(d);
    }
    if(lengths.empty())return {};
    std::sort(lengths.begin(),lengths.end());
    double base=lengths[lengths.size()/2];
    std::vector<Equations> work(statistics.size());
    if(!work.empty())statistics.read(work.data());
    std::vector<Params> estimates(params.size());params.read(estimates.data());
    std::vector<pg::Edge> edges;
    std::vector<std::array<double,3>> baselines;
    std::vector<int> index;
    for(int i=0;i<n;i++)for(int k=0;k<std::min(nv,nodes[i].lens.count);k++){
        const Link& p=nodes[i].link[k];
        int j=p.other;
        float3 z=unpack(nodes[j].lens,p.shift);
        if(!(mag(z)>1.e-7f))continue;
        double t[]={z.x,z.y,z.z},M[9]={};
        for(int u=0;u<3;u++)for(int v=0;v<3;v++)for(int a=0;a<3;a++)
            M[3*u+v]+=double(scene[j].cam.R[3*u+a])*scene[i].cam.R[3*v+a];
        edges.emplace_back(i,j,M,t,base,angleScale/shiftScale);
        index.push_back(3*(i*nv+k));
        baselines.push_back({z.x,z.y,z.z});
    }
    auto initial=estimates;
    optical::Coeff field{};
    int slabs=up(count,128);
    Buffer<optical::Information> partial(s.optics?params.size()*slabs:0);
    Buffer<optical::Information> normal(s.optics?params.size():0);
    std::vector<optical::Information> host(normal.size());
    for(int iteration=0;iteration<std::max(1,s.optics);iteration++){
        if(s.optics){
            opticalTiles<<<dim3(slabs,n*nv,3),128>>>(rows,optics,count,params.get(),partial.get());
            opticalSum<<<params.size(),96>>>(partial.get(),slabs,normal.get());
            CUDA(cudaGetLastError());
            normal.read(host.data());
        }
        for(int hold=0;hold<3;hold++){
            pg::Field pose;
            if(s.optics){
                optical::System linear(n,s.networkPrior);
                for(size_t k=0;k<edges.size();k++)
                    linear.add(edges[k],host[index[k]+hold],baselines[k],s.lengthPrior*shiftScale);
                pose=linear.solve();
            }else{
                pg::System linear(n,s.networkPrior);
                for(size_t k=0;k<edges.size();k++){
                    Equations terms=work[index[k]+hold];
                    if(s.lengthPrior>0){
                        auto& t=baselines[k];
                        double norm=t[0]*t[0]+t[1]*t[1]+t[2]*t[2];
                        double amp=s.lengthPrior*shiftScale;
                        int index=0;
                        for(int i=0;i<6;i++){
                            for(int j=i;j<6;j++,index++)
                                if(i>=3)terms.v[index]+=amp*amp*t[i-3]*t[j-3]/norm;
                            index++;
                        }
                    }
                    linear.add(edges[k],terms.v);
                }
                pose=linear.solve();
            }
            for(size_t k=0;k<edges.size();k++){
                auto q=edges[k].project(pose);
                int id=index[k]+hold;
                auto& dst=estimates[id];
                for(int a=0;a<6;a++){
                    float start=initial[id].q[a];
                    dst.q[a]=start+s.network*(float(q[a])-start);
                }
                if(s.optics){
                    for(int a=0;a<5;a++)dst.lens[a]=s.network*float(pose[n][a]);
                    if(!hold && k==0)field=optical::unscale(dst.lens);
                }
            }
        }
        params.upload(estimates.data());
    }
    return field;
}
inline float gain(const Model& m){
    return m.valid?(m.before[0]+m.before[1]-m.after[0]-m.after[1])*sqrtf(m.count[0]+m.count[1]):-1;
}
}
void calibrate(std::vector<std::unique_ptr<Level>>& pyramid,const std::vector<View>& scene,Geometry g,Field field,Settings s,Runtime& time){
    auto native=pyramid[0]->g;
    int cols=up(native.w,s.calibrateStride),rows=up(native.h,s.calibrateStride);
    int pairs=g.m*s.calibrateViews,n=cols*rows;
    if((long long)pairs*n>INT_MAX)throw std::runtime_error("too many calibration patches");
    Buffer<epi::Row> data(size_t(pairs)*n);
    if(pairs>65535)throw std::runtime_error("too many calibration pairs");
    Buffer<optical::Gradient> optics(s.optics?size_t(pairs)*n:0);
    Buffer<epi::Params> params(3*pairs);
    Buffer<epi::Model> model(pairs);
    epi::collect<<<dim3(up(n,4),pairs),dim3(32,4)>>>(g,native,field,s,cols,n,data.get(),optics.get());
    CUDA(cudaGetLastError());
    time.mark("phototracks",g.step);
    Buffer<epi::Equations> statistics(s.network>0 && !s.optics?3*pairs:0);
    epi::solve<<<dim3(pairs,3),128>>>(data.get(),n,params.get(),statistics.get());
    optical::Coeff lens{};
    if(s.network>0)lens=epi::combineGraph(scene,params,statistics,s,data.get(),optics.get(),n);
    if(s.optics){
        float maximum=0;
        for(auto& node:graph(scene,1)){
            for(int j=0;j<5;j++)for(int k=0;k<5;k++){
                auto p=make_float2((native.w-1)*.25f*j,(native.h-1)*.25f*k);
                auto q=optical::adjust(node.lens,p,lens);
                float step=hypotf(q.x-p.x,q.y-p.y);
                if(!std::isfinite(step))throw std::runtime_error("nonfinite lens field");
                maximum=std::max(step,maximum);
            }
        }
        if(s.profile){
            std::cout<<"optical_model";
            for(float v:lens.p)std::cout<<" "<<v;
            std::cout<<" grid_max_px "<<maximum<<std::endl;
        }
        if(maximum>6.f){
            time.mark("oversized_lens",g.step);
            return;
        }
    }
    epi::validate<<<pairs,128>>>(data.get(),n,params.get(),model.get(),s,optics.get());
    CUDA(cudaGetLastError());
    std::vector<epi::Model> m(pairs);
    model.read(m.data());
    time.mark("posefit",g.step);
    int accepted=0;
    for(int i=0;i<pairs;i++){
        auto& a=m[i];
        if(a.valid)accepted++;
        if(s.profile && a.count[0]+a.count[1]){
            int v=i/s.calibrateViews,k=i%s.calibrateViews;
            std::cout<<"pair_fit "<<v<<" "<<scene[v].src[k]<<" "<<a.count[0]<<" "<<a.count[1]<<" "
                     <<a.before[0]<<" "<<a.after[0]<<" "<<a.before[1]<<" "<<a.after[1]<<" "
                     <<epi::mag(a.w)<<" "<<epi::mag(a.delta)<<" "<<a.valid<<std::endl;
        }
    }
    if(s.profile)std::cout<<"pair_count "<<accepted<<" of "<<pairs<<std::endl;
    if(!accepted)return;
    for(int d=0;d<=g.step;d++){
        auto initial=graph(scene,1<<d);
        auto updated=initial;
        std::vector<unsigned> valid(g.m);
        for(int i=0;i<g.m;i++)for(int k=0;k<initial[i].lens.count;k++){
            auto p=initial[i].link[k];
            int j=p.other;
            auto& a=initial[i].lens;
            auto& b=initial[j].lens;
            float best=-1;
            if(k<s.calibrateViews){
                auto q=m[i*s.calibrateViews+k];
                if(q.valid){
                    best=epi::gain(q);updated[i].link[k]=epi::adjusted(a,b,p,q);
                    valid[i]|=1u<<k;
                }
            }
            if(s.calibrate>=3)for(int u=0;u<std::min(s.calibrateViews,initial[j].lens.count);u++){
                auto v=initial[j].link[u];
                if(v.other!=i)continue;
                auto q=m[j*s.calibrateViews+u];
                if(!q.valid || epi::gain(q)<best || (epi::gain(q)==best && i<j))continue;
                updated[i].link[k]=epi::reversed(epi::adjusted(b,a,v,q),j);
                valid[i]|=1u<<k;
            }
        }
        if(s.calibrate>=4){
            if(d || g.step)throw std::runtime_error("expected native calibration field");
            Buffer<Node> changed(g.m);changed.upload(updated.data());
            Buffer<unsigned> index(s.optics?g.m:0);
            if(s.optics)index.upload(valid.data());
            Buffer<float> proposal(g.size());
            auto grid=g.blocks();
            auto block=dim3(32,4);
            if(s.calibrate==4)epi::propose<4><<<grid,block>>>(g,field,changed.get(),s,proposal.get(),index.get(),lens);
            if(s.calibrate==5)epi::propose<5><<<grid,block>>>(g,field,changed.get(),s,proposal.get(),index.get(),lens);
            if(s.calibrate==6)epi::propose<6><<<grid,block>>>(g,field,changed.get(),s,proposal.get(),index.get(),lens);
            CUDA(cudaGetLastError());
            epi::accept<<<grid,block>>>(g,field,proposal.get());
            CUDA(cudaGetLastError());
            continue;
        }
        pyramid[d]->nodes.upload(updated.data());
        if(d==g.step && s.calibrateTransfer>0){
            Buffer<Node> old(g.m);old.upload(initial.data());
            epi::retarget<<<g.blocks(),dim3(32,4)>>>(g,field,old.get(),s.calibrateTransfer);
            CUDA(cudaGetLastError());
        }
    }
    time.mark("reproject",g.step);
}
}
