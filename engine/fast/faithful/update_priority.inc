// Overlay the latest valid estimate on the standard four-site readout.
// The old decision remains where no updated site projects legally.
// Included inside idpe::charts::mixed. No change to the optimizer.
__global__ void preferUpdated(Domain d,Maps src,Maps out,Camera a,Camera b){
    int id=blockIdx.x*blockDim.x+threadIdx.x;
    if(id>=b.width*b.height)return;
    float u=(id%b.width-b.K[2])/b.K[0],v=(id/b.width-b.K[5])/b.K[4];
    float x=u*a.K[0]+a.K[2],y=v*a.K[4]+a.K[5];
    int ix=__float2int_rd(x),iy=__float2int_rd(y);
    int owner=-1;
    float best=1.e20f,depth=0.f;
    #pragma unroll
    for(int k=0;k<4;k++){
        int cx=min(a.width-1,max(0,ix+(k>>1))),cy=min(a.height-1,max(0,iy+(k&1)));
        float r=(cx-x)*(cx-x)+(cy-y)*(cy-y);
        if(!d.chosen(cx,cy)||!(r<best))continue;
        int j=cy*a.width+cx;
        auto p=src.plane[j],n=TransformNormal2RefCam(a,p);
        float px=(cx-a.K[2])/a.K[0],py=(cy-a.K[5])/a.K[4];
        float z=lattice::transport(p.w,n.x,n.y,n.z,px,py,u,v);
        if(z>=b.depth_min*.6f && z<=b.depth_max*1.2f){
            owner=j;best=r;depth=z;
        }
    }
    if(owner>=0){
        float4 p=src.plane[owner];p.w=depth;
        out.plane[id]=p;
        out.views[id]=src.views[owner];
        // Confidence always comes from the original quarter-grid decision.
    }
}
