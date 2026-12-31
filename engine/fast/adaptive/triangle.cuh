// Included in anchors after Hit and fit are defined.
GD float3 hitNormal(Ray r,Field in,Hit h){
    if(!(h.w>0))return {};
    int x=r.x+h.x,y=r.y+h.y;
    auto n=r.lens().toWorld(x,y,in.plane[r.g.at(r.ref,x,y)]);
    return vec(n.x,n.y,n.z);
}
GD bool agree(const Panel& p,int a,int b,int c) {
    return dot3(p.norm[a],p.norm[b])>=.8660254f &&
           dot3(p.norm[b],p.norm[c])>=.8660254f &&
           dot3(p.norm[c],p.norm[a])>=.8660254f;
}
GD unsigned encode(int i,int j,int k){return unsigned(i|(j<<5)|(k<<10));}
GD int extent(Ray r,const Panel& panel,int mode,int lane,unsigned key) {
    if(!mode)return 1;
    Hit a=panel.hits[key&31],b=panel.hits[(key>>5)&31],c=panel.hits[(key>>10)&31];
    triangle::Point u{a.x,a.y},v{b.x,b.y},w{c.x,c.y};
    int radius=5*triangle::spacing(u,v,w,1000,true);
    if(radius<=5)return 1;
    // 1 = area, 2 = bound by the first strong image step on eight rays,
    // 3 = unbounded support suppresses the center, 4 = use the bound when
    // evidence of a boundary exists, otherwise rely on the remote samples.
    if(mode==1)return radius/5;
    if(mode==3)return 0;
    int limit=1000;
    if(lane<8){
        int dx=lane==0||lane==4?0:(lane<4?1:-1);
        int dy=lane==2||lane==6?0:(lane<2||lane>6?1:-1);
        float prev=r.gray();
        #pragma unroll 1
        for(int j=1;j<=radius;j++){
            int x=r.x+dx*j,y=r.y+dy*j;
            if(!r.g.in(x,y)){limit=j;break;}
            float value=r.g.gray(r.ref,x,y);
            if(fabsf(value-prev)>40){
                limit=dx&&dy?int(j*1.41421356237f):j;break;
            }
            prev=value;
        }
    }
    limit=__reduce_min_sync(full,limit);
    return triangle::spacing(u,v,w,limit,mode==2 || limit<1000);
}
// First eligible triangle with compatible normals switches the remaining
// ordered stream to compatible triples only. A previously better candidate
// remains in contention. One ballot per batch preserves that asymmetry.
GD float propose(Ray r,const Panel& a,int lane,Settings s,Random& rng,unsigned wanted,int size,
                 float4& best,unsigned& key,int& trial){
    float minError=1.e30f;
    bool gate=false;
    for(int group=0;group<s.weakTrials;group+=32){
        int row=group+lane;
        bool valid=row<s.weakTrials;
        int i=0,j=0,k=0;
        float4 p{};
        if(valid){
            int x=rng.index(size);
            int y=(x+size/3+rng.index(max(1,size/4)))%size;
            int z=(x+2*size/3+rng.index(max(1,size/4)))%size;
            i=atRank(wanted,x);j=atRank(wanted,y);k=atRank(wanted,z);
            p=fit(a.hits[i],a.hits[j],a.hits[k]);
            valid=legal(r,p);
        }
        if(s.anchorFit==2){
            bool strong=valid&&agree(a,i,j,k);
            unsigned ordered=__ballot_sync(full,strong);
            bool unlocked=!gate && !(ordered&((1u<<lane)-1));
            gate|=bool(ordered);
            valid=valid&&(unlocked||strong);
        }
        if(!valid)continue;
        float loss=0;
        #pragma unroll 4
        for(int z=0;z<32;z++){
            Hit h=a.hits[z];
            if(h.w<=0 || z==i || z==j || z==k)continue;
            loss+=triangle::discrepancy(p.x+p.y*h.x+p.z*h.y,h.rho);
        }
        if(loss<minError){minError=loss;best=p;key=encode(i,j,k);trial=row;}
    }
    return -minError;
}
