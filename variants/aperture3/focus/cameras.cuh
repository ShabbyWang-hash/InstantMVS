// Double-precision pair calibration. No privileged vertical axis or scene unit.
#pragma once
#include "optics.cuh"
namespace idpe::focus {
struct Model {
    double m[9]{},inv[9]{},t[3]{},center[3]{};
    double low,high,focal;
    explicit Model(const fs::path& path){
        std::ifstream f(path);
        std::string word;
        double r[9],v[3],k[9],pad;
        f>>word;
        for(int i=0;i<3;i++)f>>r[3*i]>>r[3*i+1]>>r[3*i+2]>>v[i];
        f>>pad>>pad>>pad>>pad>>word;
        for(auto& e:k)f>>e;
        f>>low>>pad>>pad>>high;
        if(!f || !(low>0 && high>low && k[0]>0 && k[4]>0))throw std::runtime_error("invalid focus camera");
        focal=sqrt(k[0]*k[4]);
        for(int a=0;a<3;a++)for(int b=0;b<3;b++){
            t[a]+=k[a*3+b]*v[b];
            for(int c=0;c<3;c++)m[a*3+c]+=k[a*3+b]*r[b*3+c];
        }
        for(int u=0;u<3;u++)for(int j=0;j<3;j++){
            int a=(u+1)%3,b=(u+2)%3,c=(j+1)%3,d=(j+2)%3;
            inv[3*j+u]=m[3*a+c]*m[3*b+d]-m[3*a+d]*m[3*b+c];
        }
        double det=m[0]*inv[0]+m[1]*inv[3]+m[2]*inv[6];
        if(!(det>0 && std::isfinite(det)))throw std::runtime_error("singular projection");
        for(double& h:inv)h/=det;
        for(int i=0;i<3;i++)for(int j=0;j<3;j++)center[i]-=inv[3*i+j]*t[j];
    }
    Link link(const Model& dst,int other,double scale)const{
        Link z{};
        for(int j=0;j<3;j++){
            double h[3]{};
            for(int i=0;i<3;i++)for(int k=0;k<3;k++)h[i]+=dst.m[3*i+k]*inv[3*k+j];
            (j==0?z.a:j==1?z.b:z.c)=make_float3(h[0],h[1],h[2]);
        }
        double b[3]{};
        for(int i=0;i<3;i++)for(int k=0;k<3;k++)b[i]+=dst.m[3*i+k]*(center[k]-dst.center[k])/scale;
        z.t=make_float3(b[0],b[1],b[2]);
        z.other=other;z.low=scale/(dst.high*1.2);z.high=scale/(dst.low*.6);
        return z;
    }
};
inline std::vector<Eye> calibrate(const fs::path& path,const std::vector<View>& views){
    int n=views.size();
    std::vector<Model> cams;
    std::vector<double> lengths;
    for(const auto& v:views){
        cams.emplace_back(path/"cams"/(key(v.id)+"_cam.txt"));
        const auto& q=cams.back();lengths.push_back(sqrt(q.low*q.high));
    }
    std::sort(lengths.begin(),lengths.end());
    double scale=lengths[n/2];
    std::vector<Eye> eyes(n);
    for(int i=0;i<n;i++){
        auto& v=eyes[i];const auto& q=cams[i];
        auto ray=[&](int j){return make_float3(q.inv[j]*scale,q.inv[j+3]*scale,q.inv[j+6]*scale);};
        v.a=ray(0);v.b=ray(1);v.c=ray(2);
        v.origin=make_float3(q.center[0],q.center[1],q.center[2]);
        v.lo=scale/(1.2*q.high);v.hi=scale/(.6*q.low);v.focal=q.focal;
        v.count=views[i].src.size();
        for(int k=0;k<v.count;k++){
            int j=views[i].src[k];
            v.pair[k]=q.link(cams[j],j,scale);
        }
    }
    return eyes;
}
}
