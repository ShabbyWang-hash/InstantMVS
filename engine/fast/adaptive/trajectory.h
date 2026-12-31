#pragma once
#include "motion.cuh"
#include <opencv2/core.hpp>
namespace idpe::adaptive {
namespace trajectory {
inline AngularMap pack(const cv::Matx33d& a){
    auto row=[&](int i){return vec(a(i,0),a(i,1),a(i,2));};
    return {row(0),row(1),row(2)};
}
inline Motion fit(const std::vector<cv::Vec3d>& centers,double ridge,double exponent){
    if(centers.empty() || !(ridge>0 && exponent>0))
        throw std::invalid_argument("invalid camera motion prior");
    cv::Vec3d mean(0,0,0);
    for(const auto& v:centers)mean+=v-centers.front();
    mean/=double(centers.size());
    cv::Matx33d moment=cv::Matx33d::zeros();
    for(const auto& v:centers){
        auto u=(v-centers.front())-mean;
        moment+=u*u.t();
    }
    double trace=cv::trace(moment);
    if(!(trace>0)){
        auto eye=pack(cv::Matx33d::eye());
        return {eye,eye};
    }
    cv::Matx33d basis;
    cv::Vec3d eigen;
    if(!cv::eigen(moment*(1./trace),eigen,basis))throw std::runtime_error("camera eigensystem");
    for(auto& t:eigen.val)t=std::max(0.,t)+ridge;
    // Rescale each operator to norm one. Multiplying by a scalar does
    // not change directions after projection to the sphere.
    auto matrix=[&](double e,double scale){
        cv::Matx33d a=cv::Matx33d::zeros();
        for(int k=0;k<3;k++)a(k,k)=std::pow(eigen[k]/scale,e);
        return pack(basis.t()*a*basis);
    };
    return {matrix(exponent,eigen[0]),matrix(-exponent,eigen[2])};
}
inline Motion from(const std::vector<View>& scene,double ridge,double exponent){
    std::vector<cv::Vec3d> centers;
    centers.reserve(scene.size());
    for(auto& v:scene)centers.emplace_back(v.cam.c[0],v.cam.c[1],v.cam.c[2]);
    return fit(centers,ridge,exponent);
}
}
}
