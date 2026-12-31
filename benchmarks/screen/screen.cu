// Independent GPU development screen for ETH3D threshold statistics.
// Uses float math and spatial bins. Compare finalists with ETH3D's own evaluator.
// This translation unit is NEVER linked into the reconstruction program.
#include "common.cuh"
#include "ply.hpp"
#include <cub/device/device_scan.cuh>
#include <filesystem>
#include <iostream>
#include <iomanip>
#include <algorithm>
namespace fs = std::filesystem;
namespace {
constexpr int az=2048,el=1024;
constexpr float angle=3.14159265359f/el;
constexpr int N=256;
struct Pose { Rotation R; Vec t; };
struct Laser { Pose pose; const float4* dirs; const int* offsets; };
struct ScanRef {Pose pose; std::string name;};
std::vector<ScanRef> read_poses(const std::string &path){
    std::ifstream in(path);
    std::string line,name;
    std::vector<ScanRef> scans;
    while(getline(in,line)){
        auto p=line.find("filename=\"");
        if(p!=line.npos){p+=10;name=line.substr(p,line.find('"',p)-p);}
        if(line.find("<MLMatrix44>")==line.npos)continue;
        float a[16];for(float& x:a)in>>x;
        require(!name.empty()&&in.good(),"Invalid MLP");
        Pose pose{{{a[0],a[1],a[2]},{a[4],a[5],a[6]},{a[8],a[9],a[10]}},{a[3],a[7],a[11]}};
        scans.push_back({pose,(fs::path(path).parent_path()/name).string()});
    }
    require(!scans.empty(),"Could not parse "+path);
    return scans;
}
__global__ void decode(const u8* bytes,Vec* out,int n){
    int i=blockIdx.x*N+threadIdx.x;
    if(i>=n)return;
    const u8* b=bytes+15ull*i;
    Vec q;memcpy(&q,b,12);out[i]=q;
}
__global__ void polar_count(const Vec* raw,Vec* gt,int n,Pose pose,int* idx,int* count){
    int i=blockIdx.x*N+threadIdx.x;
    if(i>=n)return;
    Vec p=raw[i];gt[i]=pose.R.mul(p)+pose.t;
    int x=__float2int_rd(atan2f(p.y,p.x)/angle)&(az-1);
    int y=min(el-1,max(0,int(acosf(clampf(p.z/p.norm(),-1,1))/angle)));
    idx[i]=x+y*az;atomicAdd(count+idx[i],1);
}
__global__ void polar_scatter(const Vec* raw,int n,const int* idx,int* current,float4* dirs){
    int i=blockIdx.x*N+threadIdx.x;
    if(i>=n)return;
    Vec p=raw[i];float r=p.norm();
    dirs[atomicAdd(current+idx[i],1)]={p.x/r,p.y/r,p.z/r,r};
}
void scan_counts(int* data, int count){
    size_t bytes=0;
    GPU(cub::DeviceScan::ExclusiveSum(nullptr,bytes,data,data,count));
    Buf<u8> workspace(bytes);
    GPU(cub::DeviceScan::ExclusiveSum(workspace.p,bytes,data,data,count));
}
DEV int threshold(float d2) {return (d2>.0001f)+(d2>.0004f)+(d2>.0025f);}
__global__ void ray_test(const Vec* pred,int n,const Laser* scans,int count,u8* state){
    int i=blockIdx.x*N+threadIdx.x;if(i>=n)return;
    Vec p=pred[i];
    // A sample is valid at a tolerance if it hits a measured surface
    // or violates at least one scanner free-space beam.
    int best=3;bool ahead=false;
    for(int s=0;s<count&&best;++s){
        Laser l=scans[s];
        Vec q=l.pose.R.trans(p-l.pose.t);
        float r=q.norm(),rh=sqrtf(q.x*q.x+q.y*q.y);
        float beam=.001125f+r*.00019198621772f;
        float h=rh<=beam?3.14159265f:asinf(beam/rh);
        float v=r<=beam?3.14159265f:asinf(beam/r);
        float u=atan2f(q.y,q.x),w=acosf(clampf(q.z/r,-1,1));
        int x0=__float2int_rd((u-h)/angle), x1=__float2int_rd((u+h)/angle);
        int y0=max(0,__float2int_rd((w-v)/angle)), y1=min(el-1,__float2int_rd((w+v)/angle));
        for(int y=y0;y<=y1&&best;++y)for(int x=x0;x<=x1&&best;++x){
            int j=(x&(az-1))+y*az;
            int end=l.offsets[j+1];
            for(int k=l.offsets[j];k<end;++k){
                float4 a=l.dirs[k];Vec d{a.x,a.y,a.z};
                float along=d.dot(q);
                if(along<0||(q-d*along).norm2()>beam*beam)continue;
                best=min(best,threshold((q-d*a.w).norm2()));
                ahead|=along<a.w;
                if(!best)break;
            }
        }
    }
    state[i]=best+(ahead?4:0);
}
DEV u64 encode(int x,int y,int z){
    return 1ull+(u64(x)&0x1fffff)+((u64(y)&0x1fffff)<<21)+((u64(z)&0x1fffff)<<42);
}
struct Table {
    u64* keys;
    int mask;
    DEV int start(u64 k)const{
        u64 a=k*0x9e3779b97f4a7c15ull;
        return mix32(u32(a>>32)^u32(a))&mask;
    }
    DEV int locate(u64 k)const{
        int h=start(k);
        while(keys[h] && keys[h]!=k) h=(h+1)&mask;
        return keys[h]?h:-1;
    }
    DEV int put(u64 k)const{
        int h=start(k);
        while(true){
            u64 old=atomicCAS(keys+h,0ull,k);
            if(!old||old==k)return h;
            h=(h+1)&mask;
        }
    }
};
int table_size(int n){
    int cap=1<<18;while(cap<1.35*n)cap*=2;
    return cap;
}
__global__ void cells(Table tb,const Vec* p,int n,int* count,int* idx) {
    int i=blockIdx.x*N+threadIdx.x;if(i>=n)return;
    Vec q=p[i]*50.f;
    int h=tb.put(encode(__float2int_rd(q.x),__float2int_rd(q.y),__float2int_rd(q.z)));
    idx[i]=h;atomicAdd(count+h,1);
}
__global__ void scatter(const Vec* raw,int n,const int* idx,int* current,Vec* sorted){
    int i=blockIdx.x*N+threadIdx.x;if(i>=n)return;
    sorted[atomicAdd(current+idx[i],1)]=raw[i];
}
__global__ void nearest(Table tb,const int* ranges,const Vec* sorted,const Vec* gt,int n,u8* state) {
    int i=blockIdx.x*N+threadIdx.x;if(i>=n)return;
    Vec p=gt[i],q=p*50.f;
    int a=__float2int_rd(q.x),b=__float2int_rd(q.y),c=__float2int_rd(q.z);
    Vec d={q.x-a-.5f,q.y-b-.5f,q.z-c-.5f};
    int best=3;
    // Search the center, 26 neighbours, then the outer shell only on misses.
    for(int r=0;r<=3&&best;++r){
        if(r>=2&&best<3)break;
        for(int z=-r;z<=r&&best;++z)for(int y=-r;y<=r&&best;++y)for(int x=-r;x<=r&&best;++x){
            if(max(abs(z),max(abs(x),abs(y)))<r)continue;
            float lb=sq(fmaxf(0.f,fabsf(d.x-x)-.5f))+sq(fmaxf(0.f,fabsf(d.y-y)-.5f))+sq(fmaxf(0.f,fabsf(d.z-z)-.5f));
            if(lb>(best==1?.250001f:best==2?1.00001f:6.2501f))continue;
            int h=tb.locate(encode(a+x,b+y,c+z));if(h<0)continue;
            int end=ranges[h+1];
            for(int k=ranges[h];k<end;++k){
                best=min(best,threshold((p-sorted[k]).norm2()));
                if(!best)break;
            }
        }
    }
    state[i]=best|4;
}
struct Cell {int sum[3],count[3];};
__global__ void count_scores(Table tb,Cell* grid,const Vec* p,int n,const u8* state,float shift) {
    int i=blockIdx.x*N+threadIdx.x;if(i>=n)return;
    int s=state[i];if(s==3)return;
    Vec q=p[i]*100.f;
    int h=tb.put(encode(__float2int_rd(q.x+shift),__float2int_rd(q.y+shift),__float2int_rd(q.z+shift)));
    Cell& cell=grid[h];
    for(int j=0;j<3;++j){
        bool hit=(s&3)<=j;
        if(hit)atomicAdd(cell.sum+j,1);
        if(hit||(s&4))atomicAdd(cell.count+j,1);
    }
}
__global__ void ratios(Cell* grid,int n,double* values) {
    int i=blockIdx.x*N+threadIdx.x;
    for(int k=0;k<3;++k) {
        int valid=i<n?grid[i].count[k]:0;
        double v=valid?double(grid[i].sum[k])/valid:0.;
        int t=valid>0;
        for(int off=16;off;off>>=1){
            v+=__shfl_down_sync(0xffffffffu,v,off);
            t+=__shfl_down_sync(0xffffffffu,t,off);
        }
        if(!(i&31)&&t){atomicAdd(values+k,v);atomicAdd(values+k+3,double(t));}
    }
}
void reduce(const Buf<Vec>& p,const Buf<u8>& state,double *out){
    int n=p.size,m=table_size(n);
    Buf<u64> keys(m);Buf<Cell> grid(m);
    Buf<double> values(6);values.zero();
    for(float shift:{0.f,.5f}){
        keys.zero();grid.zero();
        count_scores<<<divup(n,N),N>>>(Table{keys.p,m-1},grid.p,p.p,n,state.p,shift);
        ratios<<<divup(m,N),N>>>(grid.p,m,values.p);
    }
    double sums[6];values.read(sums,6);
    for(int j=0;j<3;++j)out[j]=sums[j]/std::max(1.,sums[j+3]);
}
void evaluate(const std::string &pred_path,const std::string &mlp,const std::string &save) {
    Timer timer;
    CloudFile cloud(pred_path);
    int n=cloud.count;
    Buf<Vec> pred(n);
    {Buf<u8> data(15ull*n);
    GPU(cudaMemcpy(data.p,cloud.vertices(),data.size,cudaMemcpyHostToDevice));
    decode<<<divup(n,N),N>>>(data.p,pred.p,n);}
    auto scans=read_poses(mlp);
    int m=0;
    for(auto& s:scans)m+=CloudFile(s.name,12).count;
    Buf<Vec> gt(m);
    Buf<u8> acc(n),comp(m);
    {
        std::vector<Buf<float4>> rays;std::vector<Buf<int>> offsets;std::vector<Laser> lasers;
        int base=0;
        for(auto& s:scans){
            CloudFile f(s.name,12);
            int t=f.count;Buf<Vec> xyz(t);
            GPU(cudaMemcpy(xyz.p,f.vertices(),size_t(t)*12,cudaMemcpyHostToDevice));
            rays.emplace_back(t);offsets.emplace_back(az*el+1);
            auto& off=offsets.back();off.zero();
            Buf<int> idx(t),current(off.size);
            polar_count<<<divup(t,N),N>>>(xyz.p,gt.p+base,t,s.pose,idx.p,off.p);
            scan_counts(off.p,off.size);
            GPU(cudaMemcpy(current.p,off.p,off.size*4,cudaMemcpyDeviceToDevice));
            polar_scatter<<<divup(t,N),N>>>(xyz.p,t,idx.p,current.p,rays.back().p);
            lasers.push_back({s.pose,rays.back().p,off.p});base+=t;
        }
        Buf<Laser> d;d.upload(lasers);
        ray_test<<<divup(n,N),N>>>(pred.p,n,d.p,d.size,acc.p);
        GPU(cudaDeviceSynchronize());
    }
    double a[3],c[3];reduce(pred,acc,a);
    {
        int cap=table_size(n);
        Buf<u64> keys(cap);keys.zero();Table tb{keys.p,cap-1};
        Buf<int> idx(n),counts(cap+1),current(cap+1);counts.zero();Buf<Vec> sorted(n);
        cells<<<divup(n,N),N>>>(tb,pred.p,n,counts.p,idx.p);
        scan_counts(counts.p,counts.size);
        GPU(cudaMemcpy(current.p,counts.p,counts.size*4,cudaMemcpyDeviceToDevice));
        scatter<<<divup(n,N),N>>>(pred.p,n,idx.p,current.p,sorted.p);
        nearest<<<divup(m,N),N>>>(tb,counts.p,sorted.p,gt.p,m,comp.p);
        GPU(cudaDeviceSynchronize());
    }
    reduce(gt,comp,c);
    if(!save.empty()){
        std::vector<u8> x(std::max(n,m));
        acc.read(x.data(),n);std::ofstream(save+".acc",std::ios::binary).write((char*)x.data(),n);
        comp.read(x.data(),m);std::ofstream(save+".comp",std::ios::binary).write((char*)x.data(),m);
    }
    std::cout<<std::setprecision(8)<<"{\"points\":"<<n<<",\"scan_points\":"<<m<<",\"ms\":"<<timer.ms();
    for(int k=0;k<3;++k){
        std::cout<<",\""<<(k==0?1:k==1?2:5)<<"cm\":["<<a[k]<<","<<c[k]<<","<<2*a[k]*c[k]/std::max(1e-20,a[k]+c[k])<<"]";
    }
    std::cout<<"}\n";
}
}
int main(int argc,char** argv) try {
    require(argc==3||argc==4,"screen prediction.ply scan_alignment.mlp [flag_prefix]");
    evaluate(argv[1],argv[2],argc==4?argv[3]:"");
    return 0;
} catch(std::exception& e){std::cerr<<e.what()<<"\n";return 1;}
