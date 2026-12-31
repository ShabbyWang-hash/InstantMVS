// Geometry and image levels are independently specified. All levels share
// the DPE solver, the measured cameras and a single final native fusion.
#pragma once
#include <string>
#include <sstream>
#include <vector>
#include <stdexcept>
#include <cmath>
namespace idpe::charts {
struct Level {int grid,photo,passes,iterations;};
struct Plan {
    std::vector<Level> levels;
    int output=2,transfer=2;
    int feedback=0;
    float resolution=0;
    bool centered=true,area=false;
    float aperture=0,probe=1;
    void parse(const std::string& text){
        std::istringstream in(text);std::string s;
        levels.clear();
        while(std::getline(in,s,',')){
            std::istringstream row(s);
            Level v;char a,b,c;
            if(!(row>>v.grid>>a>>v.photo>>b>>v.passes>>c>>v.iterations) ||
               a!=':'||b!=':'||c!=':'||row.peek()!=EOF)
                throw std::runtime_error("chart level expects grid:photo:passes:iterations");
            levels.push_back(v);
        }
    }
    void check(int width,int height) const {
        if(feedback<0 || feedback>8 || !(resolution>=0 && resolution<=1) || levels.empty() || levels.size()>4 || output<1 || output>3 || transfer<0 || transfer>3 ||
           !(aperture>=0 && aperture<=1 && probe>=0 && probe<=1))
            throw std::runtime_error("invalid chart plan or sampling options");
        int last=7;
        for(auto l:levels){
            if(l.grid<0||l.grid>6||l.photo<0||l.photo>6||l.passes<1||l.passes>4||
               l.iterations<1||l.iterations>6||l.grid>last||std::min(width,height)<(8<<l.grid))
                throw std::runtime_error("invalid chart scale, schedule or grid extent");
            last=l.grid;
        }
    }
};
inline Plan plan;
struct Calibration {
    int width,height;
    float kx,ky,cx,cy;
    Calibration(int w,int h,int level,bool centered):width(int(std::round(float(w)/(1<<level)))),
        height(int(std::round(float(h)/(1<<level)))),kx(float(width)/w),ky(float(height)/h),
        cx(centered?.5f*(kx-1.f):0.f),cy(centered?.5f*(ky-1.f):0.f){}
};
}
