// One table for a remote support, indexed by its nine reference lumas.
// Include inside namespace sharing, after Projector and Pair are defined.
#pragma once
namespace luma {
using Counter=unsigned long long;
struct None {};
struct X {float level,mass,mean,var;};
struct Y {float mean,var,cov;};
struct Table {X x[72];Y y[72];};
struct Rule {
    int lo,hi;
    float a,b,k,kx,inv;
    GD float evaluate(const Table& table)const{
        auto left=table.y[lo],right=table.y[hi];
        if(left.var<0 || !inv)return 2.f;
        float dy=left.mean-right.mean;
        float var=a*left.var+b*right.var+k*dy*dy;
        float cross=a*left.cov+b*right.cov+kx*dy;
        return var>1.e-5f?clampf(1.f-cross*inv*rsqrtf(var),0.f,2.f):2.f;
    }
};
// The only possible changes in sign of |level - query| are the levels
// themselves. Between two adjacent levels each tap is a linear combination
// of exp(+q/18) and exp(-q/18). Exterior tails retain the mass scale because
// the adaptive patch implementation tests *unnormalized* variance.
GD Rule prepare(const Table& table,int anchor,float q){
    int first=anchor*9;
    int lo=-1,hi=-1;
    float low=-1,high=256;
    #pragma unroll
    for(int i=0;i<9;i++){
        float t=table.x[first+i].level;
        if(t<=q && t>low){low=t;lo=first+i;}
        if(t>=q && t<high){high=t;hi=first+i;}
    }
    if(lo<0)lo=hi;
    if(hi<0)hi=lo;
    X l=table.x[lo],r=table.x[hi];
    float a,b;
    if(lo==hi){
        a=__expf(-fabsf(q-l.level)/18.f);b=0;
    }else{
        // The minimum distinct spacing in the stored half pyramid may
        // be small. Use sinh directly instead of subtracting two exponentials.
        float u=(q-l.level)/18.f,v=(r.level-q)/18.f;
        float den=1.f/sinhf(u+v);
        a=sinhf(v)*den;b=sinhf(u)*den;
    }
    float A=l.mass*a,B=r.mass*b;
    float k=A*B/(A+B);
    float dx=l.mean-r.mean;
    float vx=a*l.var+b*r.var+k*dx*dx;
    return {lo,hi,a,b,k,k*dx,vx>=1.e-5f?rsqrtf(vx):0.f};
}
GD int dx(int i){return (i%3-1)*halo;}
GD int dy(int i){return (i/3-1)*halo;}
struct Row {
    X x;
    float w[9],c[9];
    GD void init(Ray o,Seed z,float q){
        float s=0,t=0;
        #pragma unroll
        for(int i=0;i<9;i++){
            float a=o.g.gray(o.ref,o.x+z.u+dx(i),o.y+z.v+dy(i));
            float b=__expf(-.02f*sqrtf(float(dx(i)*dx(i)+dy(i)*dy(i)))-fabsf(a-q)/18.f);
            w[i]=b;c[i]=a-z.luma;s+=b;t+=b*c[i];
        }
        float mean=t/s,v=0;
        #pragma unroll
        for(int i=0;i<9;i++){
            float d=c[i]-mean;
            c[i]=w[i]*d;v+=c[i]*d;
        }
        x={q,s,mean,v};
    }
    template<bool Cached>
    GD Y observe(const Tile& tile,const Projector& proj,Seed z)const{
        auto h=proj.H;h.h=proj.at(z.u,z.v);
        if(!h.valid(proj.g))return {0,-1,0};
        float a=fetch<Cached>(tile,proj,z.u,z.v);
        float m=0,u[9];
        #pragma unroll
        for(int i=0;i<9;i++){
            u[i]=fetch<Cached>(tile,proj,z.u+dx(i),z.v+dy(i))-a;
            m+=w[i]*u[i];
        }
        m/=x.mass;
        float v=0,t=0;
        #pragma unroll
        for(int i=0;i<9;i++){
            float d=u[i]-m;
            v+=w[i]*d*d;t+=c[i]*d;
        }
        return {m,v,t};
    }
    template<bool Cached>
    GD float direct(const Tile& tile,const Projector& proj,Seed z)const{
        if(x.var<1.e-5f)return 2.f;
        auto y=observe<Cached>(tile,proj,z);
        return y.var>1.e-5f?clampf(1.f-y.cov*rsqrtf(x.var)*rsqrtf(y.var),0.f,2.f):2.f;
    }
};
GD bool usable(Seed z,int x,int y){
    int u=z.u-x,v=z.v-y;
    return z.quality>=128 && u*u+v*v>=9 && unsigned(z.u)<side && unsigned(z.v)<side;
}
template<int N> GD int index(int j,Pair pair,const Tile& tile,int x,int y,bool weak){
    if constexpr(N==2)return j?pair.b:pair.a;
    else return weak && usable(tile.seed[j],x,y)?j:-1;
}
// 72 producer rows and 256 consumer lanes have different lifetimes.
// Transfer producer ownership at the setup barrier. Adding one word to
// each row makes a full warp visit all 32 shared-memory banks.
struct Pool : Table {
    struct Saved {Row row;float pad;};
    static_assert(sizeof(Saved)==23*sizeof(float));
    Saved slots[72];
};
template<int N> struct Program {
    Row row;
    Rule weights[N];
    template<class Storage> GD void init(Storage& t,const Tile& tile,Ray o,int x,int y,float q,Pair pair,bool weak){
        int i=threadIdx.x;
        if(i<72){
            auto z=tile.seed[i/9];
            float a=o.g.gray(o.ref,o.x+z.u+dx(i%9),o.y+z.v+dy(i%9));
            row.init(o,z,a);
            t.x[i]=row.x;
            if constexpr(std::is_same_v<Storage,Pool>)t.slots[i].row=row;
        }
        __syncthreads();
        #pragma unroll
        for(int j=0;j<N;j++){
            int k=index<N>(j,pair,tile,x,y,weak);
            if(k>=0)weights[j]=prepare(t,k,q);
        }
    }
    template<class Storage> GD void publish(Storage& t,const Tile& tile,const Projector& proj)const{
        int i=threadIdx.x;
        if(i<72){
            if constexpr(std::is_same_v<Storage,Pool>)i^=i<64?32:4;
            auto z=tile.seed[i/9];
            // The preceding render barrier retires all consumers of
            // the previous output, even with a single buffer of moments.
            if(z.quality>=128 && unsigned(z.u)<side && unsigned(z.v)<side){
                if constexpr(std::is_same_v<Storage,Pool>)t.y[i]=t.slots[i].row.template observe<true>(tile,proj,z);
                else t.y[i]=row.observe<true>(tile,proj,z);
            }
        }
        __syncthreads();
    }
};
template<bool Cached>
GD float direct(const Tile& tile,const Projector& proj,Ray o,Seed z,float q){
    Row row;row.init(o,z,q);return row.direct<Cached>(tile,proj,z);
}
// Diagnostics never alter the chosen score. They measure single-evaluation
// error on the live field, independently of subsequent winner changes.
__device__ __noinline__ void compare(const Tile& tile,const Projector& proj,Ray o,
                                    Seed z,float q,float value,Counter* stats){
    float ref=direct<true>(tile,proj,o,z,q);
    float e=fabsf(value-ref);
    atomicAdd(stats,1ull);
    if(e>1.e-4f)atomicAdd(stats+1,1ull);
    if(e>.01f)atomicAdd(stats+2,1ull);
    atomicMax(stats+3,Counter(__float_as_uint(e)));
    if(!isfinite(value)||!isfinite(ref))atomicAdd(stats+4,1ull);
}
template<bool Cached,int Lookup,int N>
GD float evaluate(const Tile& tile,const Projector& proj,const Patch<6>& patch,
                  Pair pair,Ray origin,int x,int y,float q,bool weak,
                  const Table& t,const Program<N>& plan,Counter* stats){
    float base=cost<6,Cached>(tile,proj,patch,x,y);
    if(!weak)return base;
    float sum=0;int n=0;
    #pragma unroll
    for(int j=0;j<N;j++){
        int k=index<N>(j,pair,tile,x,y,weak);
        if(k<0)continue;
        auto z=tile.seed[k];
        if(!origin.g.contains(proj.at(z.u,z.v)))continue;
        float v;
        if constexpr(Cached && Lookup>=2){
            v=plan.weights[j].evaluate(t);
            if constexpr(Lookup==3)compare(tile,proj,origin,z,q,v,stats);
        }else v=direct<Cached>(tile,proj,origin,z,q);
        n++;sum+=v;
    }
    return n?.25f*base+.75f*(sum/n):base;
}
}
