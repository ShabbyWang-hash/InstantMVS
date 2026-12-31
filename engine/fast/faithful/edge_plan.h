// Reuse the exact Roberts support image and per-component Hough lines
// between levels. Labels are re-evaluated on the actual grid of each level.
#pragma once
#include <opencv2/imgproc.hpp>
#include <vector>
#include <algorithm>
#include <cmath>
cv::Mat EdgeSegment(int scale,const cv::Mat& src,int mode,bool canny,bool high);
cv::Mat Roberts(const cv::Mat& src);
namespace idpe {
inline std::vector<int> labelRuns(const cv::Mat& binary,cv::Mat& labels) {
    std::vector<int> parent(1,0);
    labels.create(binary.size(),CV_32S);
    // Preserve the reference's last assignment for each label equivalence.
    // It is subtly different from a conventional union-by-size flood fill.
    for(int y=0;y<binary.rows;y++){
        int* dst=labels.ptr<int>(y);
        const int* up=y?labels.ptr<int>(y-1):nullptr;
        auto row=binary.ptr<unsigned char>(y);
        int left=0;
        for(int x=0;x<binary.cols;x++){
            if(row[x]) left=0;
            else {
                int above=up?up[x]:0;
                if(!left) {
                    if(above)left=above;
                    else { left=static_cast<int>(parent.size());parent.push_back(left); }
                } else if(above && left!=above) {
                    parent[std::max(left,above)]=std::min(left,above);
                    left=std::min(left,above);
                }
            }
            dst[x]=left;
        }
    }
    int count=1;
    for(int i=1;i<int(parent.size());i++) parent[i]=parent[i]==i?count++:parent[parent[i]];
    std::vector<int> counts(count,0);
    for(int y=0;y<labels.rows;y++){
        auto row=labels.ptr<int>(y);
        for(int x=0;x<labels.cols;x++) {int a=parent[row[x]];row[x]=a;counts[a]++;}
    }
    return counts;
}
inline void fixBorders(cv::Mat& a){
    for(int y=0;y<a.rows;y++){
        auto r=a.ptr<unsigned char>(y);
        if(!r[1])r[0]=0;
        if(!r[a.cols-2])r[a.cols-1]=0;
    }
    for(int x=0;x<a.cols;x++){
        if(!a.ptr<unsigned char>(1)[x])a.ptr<unsigned char>(0)[x]=0;
        if(!a.ptr<unsigned char>(a.rows-2)[x])a.ptr<unsigned char>(a.rows-1)[x]=0;
    }
}
struct EdgePlan {
    struct Region {
        int size;
        std::vector<cv::Vec4i> lines;
    };
    cv::Mat binary;
    std::vector<Region> regions;
    int area=0;
    int minSize(int level) const {return area/(1024<<(level*2));}
    void initialize(const cv::Mat& gray,int largestLevel) {
        area=gray.rows*gray.cols;
        cv::Mat reduced,labels;
        cv::resize(gray,reduced,{gray.cols/2,gray.rows/2},0,0,cv::INTER_LINEAR);
        cv::resize(reduced,reduced,{reduced.cols/2,reduced.rows/2},0,0,cv::INTER_LINEAR);
        int ht=std::min(reduced.cols,reduced.rows)/30;
        binary=Roberts(reduced);
        cv::threshold(binary,binary,4,255,cv::THRESH_BINARY);
        auto cnt=labelRuns(binary,labels);
        std::vector<int> map(cnt.size(),-1);
        int small=minSize(largestLevel);
        for(size_t i=1;i<cnt.size();i++) if(cnt[i]>=small) {
            map[i]=int(regions.size());
            regions.push_back(Region{cnt[i],{}});
        }
        if(regions.empty()) return;
        // A non-member pixel that has a four-connected member is a border
        // pixel. Scatter the four neighbors of each component into its list.
        std::vector<std::vector<int>> border(regions.size());
        int w=labels.cols,h=labels.rows;
        auto raster=labels.ptr<int>();
        for(int y=0;y<h;y++) for(int x=0;x<w;x++) {
            int i=y*w+x,label=raster[i],idx=map[label];
            if(idx<0)continue;
            auto& out=border[idx];
            if(x && raster[i-1]!=label)out.push_back(i-1);
            if(x+1<w && raster[i+1]!=label)out.push_back(i+1);
            if(y && raster[i-w]!=label)out.push_back(i-w);
            if(y+1<h && raster[i+w]!=label)out.push_back(i+w);
        }
        cv::Mat mask=cv::Mat::zeros(binary.size(),CV_8U);
        for(size_t i=0;i<regions.size();i++){
            for(int k:border[i])mask.data[k]=255;
            cv::HoughLinesP(mask,regions[i].lines,1,CV_PI/180,ht,ht,ht);
            for(int k:border[i])mask.data[k]=0;
        }
    }
    cv::Mat labels(int level,int w,int h) const {
        int threshold=minSize(level);
        cv::Mat m=binary.clone(),result;
        for(const auto& a:regions) if(a.size>=threshold)
            for(const auto& v:a.lines)
                cv::line(m,{v[0],v[1]},{v[2],v[3]},cv::Scalar(255),1);
        cv::resize(m,m,{w,h},0,0,cv::INTER_LINEAR);
        cv::threshold(m,m,4,255,cv::THRESH_BINARY);
        fixBorders(m);
        auto counts=labelRuns(m,result);
        int* r=result.ptr<int>();
        for(int i=0;i<w*h;i++) if(r[i] && counts[r[i]]<=threshold) r[i]=-1;
        return result;
    }
};
inline cv::Mat fineEdges(const cv::Mat& im) {
    // Preserve the release's median threshold and Canny L2 mode.
    float hist[256]={};
    for(int y=0;y<im.rows;y++){
        auto p=im.ptr<unsigned char>(y);
        for(int x=0;x<im.cols;x++) hist[p[x]]++;
    }
    int sum=0,median=-1;
    for(int v=0;v<255;v++){
        sum+=hist[v];
        if(sum>im.rows*im.cols/2){median=v;break;}
    }
    cv::Mat m;
    cv::Canny(im,m,int((1-.67f)*median),median,3,true);
    fixBorders(m);
    return m;
}
}
