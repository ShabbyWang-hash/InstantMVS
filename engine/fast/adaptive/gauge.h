// Choose a camera coordinate system and a unit proportional to scene depth.
// Read the poses in double precision before subtracting a wide world offset.
#pragma once
#include <algorithm>
#include <cmath>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>
namespace idpe::adaptive::gauge {
struct Pose {
    double R[9]{},t[3]{},low=0,high=0;
    static Pose read(const std::string& file){
        std::ifstream f(file);
        Pose p;std::string key;
        if(!(f>>key) || key!="extrinsic")throw std::runtime_error("invalid extrinsic in "+file);
        for(int k=0;k<3;k++)f>>p.R[3*k]>>p.R[3*k+1]>>p.R[3*k+2]>>p.t[k];
        double v;
        for(int k=0;k<4;k++)f>>v;
        if(!(f>>key) || key!="intrinsic")throw std::runtime_error("invalid intrinsic in "+file);
        for(int k=0;k<9;k++)f>>v;
        if(!(f>>p.low>>v>>v>>p.high) || !(p.low>0 && p.high>p.low))
            throw std::runtime_error("invalid depth bounds in "+file);
        return p;
    }
    template<class T> void copy(T& camera)const{
        std::copy_n(R,9,camera.R);
        std::copy_n(t,3,camera.t);
        for(int k=0;k<3;k++)camera.c[k]=-(R[k]*t[0]+R[3+k]*t[1]+R[6+k]*t[2]);
        camera.depth_min=low;camera.depth_max=high;
    }
};
struct Frame {
    double inv[9]{},origin[3]{},scale;
    explicit Frame(const std::vector<Pose>& p){
        if(p.empty())throw std::runtime_error("no camera poses");
        // The supplied matrix can be a rounded rotation. Use its inverse
        // for the coordinate change to cancel a common translation.
        const double* R=p.front().R;
        for(int i=0;i<3;i++) for(int j=0;j<3;j++){
            int a=(i+1)%3,b=(i+2)%3,c=(j+1)%3,d=(j+2)%3;
            inv[3*j+i]=R[3*a+c]*R[3*b+d]-R[3*a+d]*R[3*b+c];
        }
        double det=R[0]*inv[0]+R[1]*inv[3]+R[2]*inv[6];
        if(!(std::abs(det-1.)<.001))throw std::runtime_error("invalid anchor rotation");
        for(double& v:inv)v/=det;
        std::copy_n(p.front().t,3,origin);
        std::vector<double> a;
        for(auto& q:p)a.push_back(q.low*q.high);
        auto middle=a.begin()+a.size()/2;
        std::nth_element(a.begin(),middle,a.end());
        scale=std::sqrt(*middle);
        if(!(scale>0 && std::isfinite(scale)))throw std::runtime_error("invalid depth scale");
    }
    Pose transform(const Pose& p)const{
        Pose r;
        for(int i=0;i<3;i++){
            double t=p.t[i];
            for(int j=0;j<3;j++){
                double a=0;
                for(int k=0;k<3;k++)a+=p.R[i*3+k]*inv[3*k+j];
                r.R[3*i+j]=a;t-=a*origin[j];
            }
            r.t[i]=t/scale;
        }
        r.low=p.low/scale;r.high=p.high/scale;
        return r;
    }
};
}
