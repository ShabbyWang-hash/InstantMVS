// Include inside Evidence. Keep the next support patch in independent
// registers while the current nine samples are reduced in DPE order.
struct Pending {
    float y[9];
    int status; // 0 ignores this support, 1 charges 2, 2 computes the NCC.
};
__device__ __forceinline__ Pending loadRemote(int k,Projective H,int j,int view,
                                              cudaTextureObject_t src,const DataPassHelper* h)const{
    Pending q{};
    auto pt=patch[k];
    q.status=0;
    if(pt.x<0)return q;
    if(H.outside(pt.x,pt.y,h->width,h->height)){
        q.status=int(isSet(h->selected_views_cuda[pt.x+pt.y*h->width],j-1));
        return q;
    }
    q.status=1;
    if(pt.var<1e-5f)return q;
    q.status=2;
    RECORD_TAPS(4,9);
    #pragma unroll
    for(int i=0;i<9;i++){
        auto uv=H.at(pt.x+5*(i/3-1),pt.y+5*(i%3-1));
        q.y[i]=h->layered?layeredLuma(h->layered,uv.x+.5f,uv.y+.5f,view)
                         :tex2D<float>(src,uv.x+.5f,uv.y+.5f);
    }
    return q;
}
__device__ __forceinline__ float reduceRemote(int k,const Pending& q)const{
    if(q.status!=2)return 2.f;
    float Y=0,YY=0,XY=0;
    #pragma unroll
    for(int i=0;i<3;i++){
        float a=0,b=0,c=0;
        #pragma unroll
        for(int j=0;j<3;j++){
            int l=3*i+j,n=36+9*(k-1)+l;
            float y=q.y[l],weight=w[n];
#ifdef IDPE_ORDER_MOMENTS
            terms(a,b,c,weight,wx[n],y);
#else
            a+=weight*y;b+=weight*y*y;c+=wx[n]*y;
#endif
        }
#ifdef IDPE_ORDER_MOMENTS
        Y=__fadd_rn(Y,a);YY=__fadd_rn(YY,b);XY=__fadd_rn(XY,c);
#else
        Y+=a;YY+=b;XY+=c;
#endif
    }
#ifdef IDPE_ORDER_MOMENTS
    return costOf(k,Y,YY,XY);
#else
    auto p=patch[k];
    float ybar=Y*p.inv,vy=YY*p.inv-ybar*ybar;
    if(vy<1e-5f)return 2;
    return fmaxf(0.f,fminf(2.f,1.f-(XY*p.inv-p.mean*ybar)/sqrtf(p.var*vy)));
#endif
}
__device__ __forceinline__ float streamRemote(float center,Projective H,int j,int view,
                                               cudaTextureObject_t src,const DataPassHelper* h)const{
    unsigned bits=__float_as_uint(sums[0][0]);
    int k=1,count=0;
    Pending now=loadRemote(k,H,j,view,src,h);
    float sum=0;
    #pragma unroll 1
    do{
        int next=__ffs(bits);
        bits&=bits-1;
        Pending future{};
        if(bits)future=loadRemote(next,H,j,view,src,h);
        if(now.status){
            float value=reduceRemote(k,now);
            sum+=value;
            #pragma unroll 1
            for(int i=k+1;i<next;i++)sum+=value;
            count+=next-k;
        }
        if(bits)now=future;
        k=next;
    }while(bits);
    return count?.25f*center+.75f*fminf(2.f,sum/count):center;
}
