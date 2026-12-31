#pragma once
#include "common.h"
#include <filesystem>
#include <fstream>
#include <map>
#include <iomanip>
#include <sstream>
namespace idpe {
namespace fs=std::filesystem;
inline std::string key(int id) {
    std::ostringstream s; s<<std::setfill('0')<<std::setw(8)<<id;
    return s.str();
}
inline Camera readCamera(const fs::path& file) {
    std::ifstream f(file);
    std::string s;
    Camera c{};
    f>>s;
    if(s!="extrinsic") throw std::runtime_error("bad camera: "+file.string());
    for(int i=0;i<3;i++) f>>c.R[3*i]>>c.R[3*i+1]>>c.R[3*i+2]>>c.t[i];
    float pad;
    for(int i=0;i<4;i++) f>>pad;
    f>>s;
    if(s!="intrinsic") throw std::runtime_error("bad intrinsics: "+file.string());
    for(auto &x:c.K) f>>x;
    for(int j=0;j<3;j++) c.c[j]=-float(double(c.R[j])*c.t[0]+double(c.R[j+3])*c.t[1]+double(c.R[j+6])*c.t[2]);
    float interval,levels;
    f>>c.depth_min>>interval>>levels>>c.depth_max;
    if(!f || !(c.depth_max>c.depth_min && c.depth_min>0 && c.K[0]>0 && c.K[4]>0))
        throw std::runtime_error("invalid camera or depth interval: "+file.string());
    return c;
}
inline std::vector<View> loadViews(const fs::path& root) {
    std::ifstream f(root/"pair.txt");
    int m;
    if(!(f>>m)||m<=1||m>100000) throw std::runtime_error("expected a DPE pair.txt");
    std::vector<View> views(m);
    std::map<int,int> ids;
    bool blocks=fs::exists(root/"blocks");
    for(int i=0;i<m;i++){
        int ns;
        auto &v=views[i];
        if(!(f>>v.id>>ns) || v.id<0 || ns<0 || ns>m || !ids.emplace(v.id,i).second)
            throw std::runtime_error("invalid reference list");
        for(int j=0;j<ns;j++){
            int id; float w;
            if(!(f>>id>>w)) throw std::runtime_error("malformed source pair");
            if(w>0) {
                if(id==v.id || std::find(v.src.begin(),v.src.end(),id)!=v.src.end())
                    throw std::runtime_error("self or duplicated positive pair");
                v.src.push_back(id);
            }
        }
        if(v.src.empty() || v.src.size()>=MAX_IMAGES) throw std::runtime_error("require 1..31 positive sources");
        v.jpeg=(root/"images"/(key(v.id)+".jpg")).string();
        if(blocks) v.block=(root/"blocks"/("mask_"+std::to_string(v.id)+".jpg")).string();
        v.cam=readCamera(root/"cams"/(key(v.id)+"_cam.txt"));
    }
    for(auto& v:views) for(auto& j:v.src) j=ids.at(j);
    return views;
}
}
