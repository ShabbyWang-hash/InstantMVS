// Visualize a full-resolution InstantMVS plane dump and its fused cloud.
// Build from the repository root with -I. and OpenCV 4 (see mipnerf360.md).
#include "engine/fast/adaptive/gauge.h"
#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>
namespace fs = std::filesystem;
namespace gauge = idpe::adaptive::gauge;
using namespace cv;

#pragma pack(push, 1)
struct PointBGR { float x, y, z; unsigned char b, g, r; };
#pragma pack(pop)
static_assert(sizeof(PointBGR) == 15);

Mat render(const fs::path& ply, Size size, const Matx44d& pose, const Matx33d& K) {
    std::ifstream file(ply, std::ios::binary);
    std::string line;
    bool bgr = false;
    size_t count = 0;
    while (std::getline(file, line) && line != "end_header") {
        if (line.rfind("element vertex ", 0) == 0) count = std::stoull(line.substr(15));
        if (line == "property uchar diffuse_blue") bgr = true;
    }
    auto offset = file.tellg();
    if (!file || !count || !bgr || fs::file_size(ply) - offset != count * sizeof(PointBGR))
        throw std::runtime_error("Expected an InstantMVS XYZBGR point cloud");
    constexpr int ss = 2;
    constexpr float radius = 1.25f * ss;
    Mat3b image(size*ss, Vec3b(27, 19, 13));
    Mat1f zbuf(size*ss, std::numeric_limits<float>::infinity());
    PointBGR p;
    for (size_t i=0; i<count; ++i) {
        if (!file.read(reinterpret_cast<char*>(&p), sizeof(p))) throw std::runtime_error("Truncated cloud");
        Vec4d q = pose * Vec4d(p.x, p.y, p.z, 1);
        if (!(q[2] > 0)) continue;
        const float u = (K(0,0)*q[0]/q[2]+K(0,2)+.5)*ss-.5;
        const float v = (K(1,1)*q[1]/q[2]+K(1,2)+.5)*ss-.5;
        if (!(u>=-radius && u<image.cols+radius && v>=-radius && v<image.rows+radius)) continue;
        for (int y=std::max(0, int(std::ceil(v-radius))); y<=std::min(image.rows-1,int(v+radius)); ++y)
            for (int x=std::max(0, int(std::ceil(u-radius))); x<=std::min(image.cols-1,int(u+radius)); ++x)
                if ((u-x)*(u-x)+(v-y)*(v-y) <= radius*radius && q[2] < zbuf(y,x)) {
                    zbuf(y,x) = float(q[2]);
                    image(y,x) = Vec3b(p.b,p.g,p.r);
                }
    }
    Mat reduced;
    resize(image, reduced, size, 0, 0, INTER_AREA);
    std::cout << count << " fused vertices\n";
    return reduced;
}

int main(int argc, char** argv) try {
    if (argc<3 || argc>4 || (argc==4 && std::string(argv[3])!="--gauge"))
        throw std::runtime_error("Usage: preview OUTPUT_DIR VIEW_INDEX [--gauge]");
    const fs::path root=argv[1];
    const int view=std::stoi(argv[2]);
    std::ifstream pairs(root/"pair.txt");
    int views=0;
    if (!(pairs>>views) || view<0 || view>=views) throw std::runtime_error("Invalid view index");
    std::vector<gauge::Pose> poses;
    fs::path camera;
    int id=0;
    for (int i=0; i<views; ++i) {
        int ref, n;
        if (!(pairs>>ref>>n) || n<0) throw std::runtime_error("Invalid pair file");
        for (int j=0; j<n; ++j) {
            int other; double score;
            if (!(pairs>>other>>score)) throw std::runtime_error("Invalid pair entry");
        }
        const auto path=root/"cams"/format("%08d_cam.txt",ref);
        poses.push_back(gauge::Pose::read(path.string()));
        if (i==view) {camera=path; id=ref;}
    }
    const float scale=argc==4 ? float(gauge::Frame(poses).scale) : 1.f;
    Matx44d pose;
    Matx33d K;
    std::string key;
    std::ifstream cam(camera);
    cam>>key;
    for (auto& v:pose.val) cam>>v;
    cam>>key;
    for (auto& v:K.val) cam>>v;
    if (!cam || K(0,0)<=0 || K(1,1)<=0) throw std::runtime_error("Invalid intrinsics");
    Size size=imread((root/"images"/format("%08d.jpg",id)).string(), IMREAD_UNCHANGED).size();
    const auto path=root/"maps/0.planes";
    const size_t bytes=size.area()*sizeof(Vec4f);
    if (!bytes || fs::file_size(path)!=bytes*views) throw std::runtime_error("Incorrect full-resolution dump size");
    Mat4f planes(size);
    std::ifstream dump(path, std::ios::binary);
    dump.seekg(view*bytes);
    if (!dump.read(reinterpret_cast<char*>(planes.data), bytes)) throw std::runtime_error("Truncated plane dump");
    Mat1f depth(size, 0.f);
    Mat3f normals(size, Vec3f(0,0,0));
    Mat3b colors(size, Vec3b(0,0,0));
    std::vector<float> valid;
    for (int y=0; y<size.height; ++y) for (int x=0; x<size.width; ++x) {
        const auto p=planes(y,x);
        // Lens::toWorld before the rotation into world space.
        Vec3f n(-K(0,0)*p[1], -K(1,1)*p[2], -p[0]+(x-K(0,2))*p[1]+(y-K(1,2))*p[2]);
        double length=norm(n);
        if (!(p[0]>0 && length>0 && std::isfinite(length) && std::isfinite(scale/p[0]))) continue;
        n *= float(1./length);
        depth(y,x)=scale/p[0];
        normals(y,x)=n;
        colors(y,x)=Vec3b(Vec3f(1-n[2],1+n[1],1+n[0])*127.5f);
        valid.push_back(p[0]);
    }
    if (valid.empty()) throw std::runtime_error("No valid planes");
    std::sort(valid.begin(),valid.end());
    float lo=valid[valid.size()/100], hi=valid[valid.size()*99/100];
    Mat1b indices(size,uchar(0));
    for (int y=0; y<size.height; ++y) for (int x=0; x<size.width; ++x)
        if (depth(y,x)>0) indices(y,x)=saturate_cast<uchar>(19+205*std::clamp((planes(y,x)[0]-lo)/std::max(hi-lo,1e-9f),0.f,1.f));
    Mat heat;
    applyColorMap(indices,heat,COLORMAP_TURBO);
    heat.setTo(Scalar(0,0,0),depth==0);
    Mat cloud=render(root/"DPE/DPE.ply",size,pose,K);
    const auto out=root/"preview"/format("%08d",id);
    fs::create_directories(out);
    if (!imwrite((out/"cloud.png").string(),cloud) || !imwrite((out/"depth.png").string(), heat) ||
        !imwrite((out/"normals.png").string(),colors)) throw std::runtime_error("Cannot write preview");
    // Raw float32 arrays, row major. Normals retain the original signed XYZ components.
    auto write=[&](const char* name, const Mat& array) {
        std::ofstream f(out/name,std::ios::binary);
        f.write(reinterpret_cast<const char*>(array.data),array.total()*array.elemSize());
        f.close();
        if (!f) throw std::runtime_error("Cannot save float map");
    };
    write("depth.f32",depth);
    write("normals.f32",normals);
    std::cout << size << " view " << id << ", valid " << valid.size() << ", scale " << scale
              << ", depth display range " << scale/hi << " to " << scale/lo << '\n';
    return 0;
} catch(const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
