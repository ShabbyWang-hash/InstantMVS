// Deterministic pinhole point rasterizer for DPE-MVS and InstantMVS binary PLY files.
#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <limits>
#include <string>
#include <stdexcept>
#include <vector>
#include <cmath>

#pragma pack(push,1)
struct Vertex {float x,y,z; uint8_t b,g,r;};
#pragma pack(pop)
static_assert(sizeof(Vertex)==15);

int main(int argc, char **argv) try {
    if (argc!=6) throw std::runtime_error("render cloud.ply camera.txt input_width input_height output.jpg");
    std::ifstream cam(argv[2]);
    std::string word;
    cv::Matx44d ext;
    cv::Matx33d k;
    cam >> word;
    if(word!="extrinsic") throw std::runtime_error("Expected extrinsics");
    for(auto &v:ext.val) cam >> v;
    cam >> word;
    if(word!="intrinsic") throw std::runtime_error("Expected intrinsics");
    for(auto &v:k.val) cam >> v;
    if(!cam) throw std::runtime_error("Incomplete camera data");
    constexpr int w=1152, h=768, scale=2, W=w*scale, H=h*scale;
    const double sx=double(W)/std::stoi(argv[3]),sy=double(H)/std::stoi(argv[4]);
    cv::Matx33d resize(sx,0,0,0,sy,0,0,0,1);
    auto p=resize*k*ext.get_minor<3,4>(0,0);
    std::ifstream f(argv[1],std::ios::binary);
    uint64_t count=0;
    std::string line;
    bool binary=false, bgr=false;
    while(std::getline(f,line) && line!="end_header"){
        if(line=="format binary_little_endian 1.0") binary=true;
        if(line.rfind("element vertex ",0)==0) count=std::stoull(line.substr(15));
        if(line=="property uchar diffuse_blue"||line=="property uchar blue") bgr=true;
    }
    if (!binary || !count || !f || !bgr) throw std::runtime_error("Expected a DPE XYZ-BGR cloud");
    std::vector<Vertex> block(65536);
    std::vector<float> depth(W*H,std::numeric_limits<float>::infinity());
    cv::Mat3b frame(H,W,cv::Vec3b(29,21,15));
    constexpr float radius=1.5f;
    for(uint64_t n=0;n<count;) {
        size_t size=std::min<uint64_t>(block.size(),count-n);
        f.read(reinterpret_cast<char*>(block.data()),size*sizeof(Vertex));
        if(!f) throw std::runtime_error("Truncated cloud");
        n+=size;
        for(size_t i=0;i<size;++i){
            const auto &a=block[i];
            auto q=p*cv::Vec4d(a.x,a.y,a.z,1.0);
            if(!(q[2]>0)) continue;
            float u=q[0]/q[2],v=q[1]/q[2],z=q[2];
            if(!(u>=0 && u<W && v>=0 && v<H)) continue;
            for(int y=std::max(0,int(v)-1); y<=std::min(H-1,int(v)+1); ++y)
            for(int x=std::max(0,int(u)-1); x<=std::min(W-1,int(u)+1); ++x){
                float dx=(x+.5f)-u,dy=(y+.5f)-v;
                float &nearZ=depth[y*W+x];
                if(dx*dx+dy*dy<radius*radius && z<nearZ){
                    nearZ=z;
                    frame(y,x)={a.b,a.g,a.r};
                }
            }
        }
    }
    cv::Mat out;
    cv::resize(frame,out,{w,h},0,0,cv::INTER_AREA);
    if(!cv::imwrite(argv[5],out,{cv::IMWRITE_JPEG_QUALITY,93})) throw std::runtime_error("Could not save rendering");
    std::cout << count << " points, " << argv[5] << std::endl;
    return 0;
} catch(const std::exception& e) { std::cerr<<e.what()<<'\n';return 1; }
