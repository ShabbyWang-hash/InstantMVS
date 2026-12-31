// Diagnostic input maps have already been solved at every pixel. After
// extract, expand can access only the compact tangents and state labels.
namespace diagnostic::lattice_test {
int stride=0,policy=2;
__global__ void extract(Maps forest,Maps sparse,int width,int cols,int count,int s){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=count)return;
    int j=((i/cols)*width+i%cols)*s;
    sparse.plane[i]=forest.plane[j];
    sparse.state[i]=forest.state[j];
}
__global__ void expand(Maps sparse,Maps out,Camera c,int cols,int rows,int s,int mode){
    int id=blockIdx.x*blockDim.x+threadIdx.x;
    if(id>=c.width*c.height)return;
    if(s==1){
        out.plane[id]=sparse.plane[id];
        out.state[id]=sparse.state[id];
        return;
    }
    int x=id%c.width,y=id/c.width;
    float u=(x-c.K[2])/c.K[0],v=(y-c.K[5])/c.K[4];
    lattice::Depth depths[4];
    int address[4];
    #pragma unroll
    for(int i=0;i<4;i++){
        int ax=min(cols-1,x/s+(i>>1)),ay=min(rows-1,y/s+(i&1));
        int pos=ay*cols+ax;address[i]=pos;
        float4 p=sparse.plane[pos];
        float nx=c.R[0]*p.x+c.R[1]*p.y+c.R[2]*p.z;
        float ny=c.R[3]*p.x+c.R[4]*p.y+c.R[5]*p.z;
        float nz=c.R[6]*p.x+c.R[7]*p.y+c.R[8]*p.z;
        float a=(ax*s-c.K[2])/c.K[0],b=(ay*s-c.K[5])/c.K[4];
        float dx=float(x-ax*s)/s,dy=float(y-ay*s)/s;
        depths[i]={lattice::transport(p.w,nx,ny,nz,a,b,u,v),dx*dx+dy*dy};
    }
    int j=lattice::select(depths,mode);
    float4 plane{};uchar label=WEAK;
    if(j>=0){
        plane=sparse.plane[address[j]];
        plane.w=depths[j].z;label=sparse.state[address[j]];
    }
    out.plane[id]=plane;
    out.state[id]=label;
}
void apply(const std::vector<View>& scene,std::vector<MapOwner>& restored){
    if(!stride)return;
    if(stride<1 || stride>64 || policy<1 || policy>3)
        throw std::runtime_error("invalid diagnostic lattice");
    int w=scene.front().cam.width,h=scene.front().cam.height;
    int cols=(w-1)/stride+1,rows=(h-1)/stride+1;
    MapOwner sparse(cols*rows);
    for(size_t i=0;i<scene.size();i++){
        auto dst=restored[i].get();
        extract<<<(cols*rows+255)/256,256>>>(dst,sparse.get(),w,cols,cols*rows,stride);
        CUDA(cudaGetLastError());
        expand<<<(w*h+255)/256,256>>>(sparse.get(),dst,scene[i].cam,cols,rows,stride,policy);
        CUDA(cudaGetLastError());
    }
    std::cout<<"diagnostic tangent lattice "<<cols<<" "<<rows<<" stride "<<stride<<" policy "<<policy<<std::endl;
}
}
