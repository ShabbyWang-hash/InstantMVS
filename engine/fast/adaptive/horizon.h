// Data-dependent support near the lower envelope of the calibrated views.
// The camera plane provides only a search direction. All offsets, tilts,
// scatter and color statistics come from independent multi-view ties.
#pragma once
#include "rig.cuh"
#include <opencv2/core.hpp>
#include <numeric>
#include <vector>
namespace idpe::adaptive::horizon {
struct Basis {
    float3 origin,u,v,up;
    float scatter=0,aspect=0;
    static Basis from(const std::vector<View>& scene) {
        cv::Vec3d mean(0,0,0),sky(0,0,0);
        for(auto& r:scene)for(int j=0;j<3;j++){
            mean[j]+=r.cam.c[j];
            sky[j]-=r.cam.R[3+j];
        }
        mean/=double(scene.size());
        cv::Matx33d gram=cv::Matx33d::zeros(),axes;
        for(auto& r:scene){
            cv::Vec3d a(r.cam.c[0],r.cam.c[1],r.cam.c[2]);
            auto q=a-mean;
            gram+=q*q.t();
        }
        cv::Vec3d values;
        cv::eigen(gram,values,axes);
        cv::Vec3d x(axes(0,0),axes(0,1),axes(0,2));
        cv::Vec3d z(axes(2,0),axes(2,1),axes(2,2));
        if(z.dot(sky)<0)z=-z;
        if(z.dot(sky)<.80*cv::norm(sky) || values[1]<.001*values[0]){
            z=sky/std::max(1e-8,cv::norm(sky));
            x=cv::normalize(x-z*x.dot(z));
        }
        auto y=z.cross(x);
        auto pack=[](cv::Vec3d a){return vec(a[0],a[1],a[2]);};
        return {pack(mean),pack(x),pack(y),pack(z),
                float(std::sqrt(std::max(0.,values[2])/scene.size())),
                float(std::sqrt(std::max(0.,values[1])/std::max(values[0],1e-12)))};
    }
    AD float3 local(float3 p)const{
        float3 d=vec(p.x-origin.x,p.y-origin.y,p.z-origin.z);
        return vec(dot3(d,u),dot3(d,v),-dot3(d,up));
    }
};
struct Sample {
    float4 pos;  // camera-plane coordinates, positive down, reliability
    float4 color;
};
struct Estimate {
    Basis b;
    float a=0,d=0,c=0;
    float center=0,narrow=0,broad=0,spread=0,outer=0;
    float3 tint{},mad{};
    int members=0;
    bool planar=false;
    AD float residual(float3 X)const{
        auto t=b.local(X);
        return t.z-(c+a*t.x+d*t.y);
    }
    AD float3 axis()const{return madd(b.u,a,madd(b.v,d,b.up));}
};
// One log-height histogram covers scenes with different units and baselines.
// A broad peak supports a search band. Only narrow, spatially dispersed
// inliers can directly define a single tangent across all cameras.
inline Estimate estimate(Basis basis,const std::vector<Sample>& sample){
    Estimate model{basis};
    constexpr int bins=8192;
    constexpr double bin=1./256.;
    std::vector<double> count(bins,0.);
    double total=0.;
    for(auto s:sample){
        auto v=s.pos;
        if(!(v.z>0 && v.w>0))continue;
        double u=std::log(double(v.z))/bin+bins/2;
        if(!(u>1 && u<bins-2))continue;
        int k=int(u);
        count[k]+=v.w*(1.-(u-k)); count[k+1]+=v.w*(u-k); total+=v.w;
    }
    if(total<10)return model;
    std::vector<double> prefix(bins+1);
    std::partial_sum(count.begin(),count.end(),prefix.begin()+1);
    int index=0;
    double high=0;
    for(int i=50;i<bins-50;i++){
        double local=prefix[i+3]-prefix[i-2];
        double broad=prefix[i+23]-prefix[i-22];
        double value=local+.05*broad;
        if(value>high){high=value;index=i;}
    }
    if(!index)return model;
    double start=std::exp(double(index-bins/2)*bin);
    model.center=float(start);
    double a=0,b=0,h=start;
    for(double scale:{.024,.016,.011,.008,.006,.005}){
        cv::Matx33d M=cv::Matx33d::zeros();
        cv::Vec3d V(0,0,0);
        for(auto s:sample){
            auto p=s.pos;if(p.w<=0)continue;
            double z=p.z-h-a*p.x-b*p.y;
            double r=z/(scale*start);
            if(!(std::abs(r)<1.))continue;
            cv::Vec3d t(p.x,p.y,1);
            double k=p.w*(1.-r*r)*(1.-r*r);
            M+=(t*t.t())*k; V+=t*(k*z);
        }
        if(M(2,2)<6)break;
        M(0,0)+=M(2,2)*start*start*.01;
        M(1,1)+=M(2,2)*start*start*.01;
        cv::Vec3d delta;
        if(!cv::solve(M,V,delta,cv::DECOMP_CHOLESKY))break;
        a+=delta[0];b+=delta[1];h+=delta[2];
    }
    model.a=a;model.d=b;model.c=h;
    double fine=0,near=0,outer=0;
    std::vector<float> luma,cb,cr;
    cv::Vec2d sum(0,0);cv::Matx22d gram=cv::Matx22d::zeros();
    for(auto s:sample){
        auto p=s.pos;
        if(p.w<=0)continue;
        double z=(p.z-h-a*p.x-b*p.y)/h;
        if(z>.08)outer+=p.w;
        if(std::abs(z)<.07)near+=p.w;
        if(!(std::abs(z)<.008))continue;
        fine+=p.w; model.members++;
        cv::Vec2d t(p.x,p.y);
        sum+=t*double(p.w);
        gram+=(t*t.t())*double(p.w);
        luma.push_back(s.color.x);cb.push_back(s.color.y);cr.push_back(s.color.z);
    }
    if(fine<=0)return model;
    gram=gram*(1./fine)-(sum*sum.t())*(1./(fine*fine));
    model.spread=std::sqrt(std::max(0.,cv::determinant(gram)))/(h*h);
    auto median=[](std::vector<float>& v){
        auto it=v.begin()+v.size()/2;
        std::nth_element(v.begin(),it,v.end());return *it;
    };
    auto deviation=[&](std::vector<float>& v,float avg){
        for(float& x:v)x=std::abs(x-avg);
        return median(v);
    };
    model.narrow=fine/total;model.broad=near/total;model.outer=outer/total;
    model.tint=vec(median(luma),median(cb),median(cr));
    model.mad=vec(deviation(luma,model.tint.x),deviation(cb,model.tint.y),deviation(cr,model.tint.z));
    model.planar=model.members>=36 && fine>.22*near && model.spread>.055f &&
                 fine>.012*total && outer<.38*total && basis.scatter<.06*h;
    return model;
}
inline std::ostream& operator<<(std::ostream& f,const Estimate& p) {
    f<<"height "<<p.center<<" fitted "<<p.c<<" slopes "<<p.a<<" "<<p.d
     <<" scatter "<<p.b.scatter<<" width "<<p.spread<<" members "<<p.members
     <<" narrow "<<p.narrow<<" broad "<<p.broad<<" beyond "<<p.outer<<" planar "<<int(p.planar)
     <<" color "<<p.tint.x<<" "<<p.tint.y<<" "<<p.tint.z<<" mad "<<p.mad.x<<" "<<p.mad.y<<" "<<p.mad.z;
    return f;
}
}
