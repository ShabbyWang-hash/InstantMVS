// Bridge from the resident implementation into the adaptive solver. Compiled
// into a separate object. Never consumes a snapshot, pose correction or scan.
#pragma once
__global__ void materialize(cudaTextureObject_t layers,float* pixels,int ref,int w,int h) {
    int x=blockIdx.x*blockDim.x+threadIdx.x,y=blockIdx.y*blockDim.y+threadIdx.y;
    if(x<w && y<h)pixels[y*w+x]=tex2DLayered<float>(layers,x+.5f,y+.5f,ref);
}
__global__ void toInverse(Maps in,Camera original,Camera target,int ref,float4* planes,
                          unsigned* masks,uchar* quality,const float* currentCost){
    int x=blockIdx.x*blockDim.x+threadIdx.x,y=blockIdx.y*blockDim.y+threadIdx.y;
    if(x>=target.width || y>=target.height)return;
    float dx=(x-target.K[2])/target.K[0],dy=(y-target.K[5])/target.K[4];
    int u=min(original.width-1,max(0,__float2int_rn(dx*original.K[0]+original.K[2])));
    int v=min(original.height-1,max(0,__float2int_rn(dy*original.K[4]+original.K[5])));
    int j=v*original.width+u;
    float4 p=in.plane[j];
    float4 n=TransformNormal2RefCam(original,p);
    float planeZ=p.w*(n.z+n.x*(u-original.K[2])/original.K[0]+n.y*(v-original.K[5])/original.K[4]);
    float rho=(n.z+n.x*dx+n.y*dy)/planeZ;
    float a=n.x/planeZ,b=n.y/planeZ;
    float high=1.f/(target.depth_min*.6f),low=1.f/(target.depth_max*1.2f);
    if(!(rho>=low && rho<=high && a*a+b*b<144.f*rho*rho)){
        a=0;b=0;
        float fallback=1.f/p.w;
        rho=(fallback>=low && fallback<=high)?fallback:.5f*(low+high);
    }
    int i=(ref*target.height+y)*target.width+x;
    float cost=fminf(2.f,fmaxf(0.f,currentCost[j]));
    planes[i]=make_float4(rho,a/target.K[0],b/target.K[4],cost);
    masks[i]=in.views[j];
    quality[i]=in.state[j]==STRONG?190:0;
}
void bootstrap(const std::vector<View>& scene,const pictures::Pictures& photos,cudaTextureObject_t layer,
               int width,int height,int shift,SeedPlan plan,int threads,unsigned seed,
               float4* result,unsigned* mask,uchar* quality) {
    const int count=int(scene.size());
    Config cfg;
    cfg.threads=threads;cfg.seed=seed;
    cfg.matrix=!plan.rows;cfg.rows=plan.rows;
    int coarse=shift+int(plan.first>0);
    std::vector<cv::Mat> gray(count),lowest(count);
    std::vector<Camera> target(count);
    for(int i=0;i<count;i++){
        Camera a=scene[i].cam;
        a.width=width;a.height=height;
        a.K[0]/=1<<shift;a.K[4]/=1<<shift;
        a.K[2]=(a.K[2]+.5f)/(1<<shift)-.5f;
        a.K[5]=(a.K[5]+.5f)/(1<<shift)-.5f;
        target[i]=a;
    }
    bool exact=plan.first || plan.linear;
    if(exact){
        cv::setNumThreads(1);
        for(int i=0;i<count;i++){
            gray[i].create(photos.h,photos.w,CV_8U);
            CUDA(cudaMemcpy(gray[i].data,photos[i].y,size_t(photos.w)*photos.h,cudaMemcpyDeviceToHost));
        }
    }
    std::vector<MapOwner> maps(count);
    std::vector<EdgePlan> plans(count);
    int ow=0,oh=0;
    for(int e=coarse;e>=shift;e--){
        int step=coarse-e,passes=e==shift?plan.passes:plan.first;
        std::unique_ptr<Scale> scale;
        if(exact) {
            scale=prepare(scene,gray,plans,e,coarse,threads);
            if(!step) lowest=scale->edges;
        }else {
            scale=std::make_unique<Scale>(count);scale->level=shift;
            scale->w=width;scale->h=height;scale->div=1<<shift;scale->cams=target;
        }
        int w=scale->w,h=scale->h,n=w*h;
        if(w<4 || h<4)throw std::runtime_error("bootstrap dimensions too small");
        Layers layers;
        layers.create(w,h,count);
        auto images=std::make_unique<Texture[]>(count),depth=std::make_unique<Texture[]>(count);
        Buffer<float> temporary(exact?0:n);
        for(int i=0;i<count;i++){
            images[i].create(w,h);depth[i].create(w,h);
            if(exact)images[i].set(scale->img[i].data,cudaMemcpyHostToDevice);
            else {
                materialize<<<dim3((w+31)/32,(h+3)/4),dim3(32,4)>>>(layer,temporary.get(),i,w,h);
                images[i].set(temporary.get(),cudaMemcpyDeviceToDevice);
            }
            layers.load(i,images[i]);
            MapOwner current(n);
            if(step)upsample<<<(n+255)/256,256>>>(maps[i].get(),current.get(),ow,oh,w,h);
            maps[i]=std::move(current);
        }
        ow=w;oh=h;
        Scratch scratch(n,lowest[0].total());
        std::cout<<"DPE seed "<<w<<"x"<<h<<" passes "<<passes<<" iterations "<<plan.rounds<<std::endl;
        for(int pass=0;pass<passes;pass++)for(int ref=0;ref<count;ref++){
            visit(cfg,scene,*scale,lowest,images.get(),depth.get(),layers.tex,maps,scratch,step,pass,ref,plan.rounds);
            if(e==shift && pass+1==passes){
                toInverse<<<dim3((width+31)/32,(height+3)/4),dim3(32,4)>>>(maps[ref].get(),scale->cams[ref],target[ref],
                             ref,result,mask,quality,scratch.cost.get());
                CUDA(cudaGetLastError());
            }
        }
    }
}
