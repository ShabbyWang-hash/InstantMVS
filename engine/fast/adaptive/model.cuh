#pragma once
#include "motion.cuh"
#include "coalescence.h"
#include "resolution.h"
#include "region_height.h"
#include "pictures.cuh"
#include "bootstrap.h"
#include <cuda_fp16.h>
#include <memory>
#include <chrono>
#include <iostream>
namespace idpe::adaptive {
struct Settings {
    SeedPlan core;
    coalescence::Plan tree;
    FusionRule rule;
    bool floatImages=false,boundFusion=false;
    int start=4,levels[7]={0,0,1,3,5,6,6};
    int orient=0;
    int knots=0,knotRule=2,knotExtent=0,imageFloor=0,readStep=1;
    Motion motion{};
    float4* orientationTable=nullptr;
    float normalPrior=0,normalModels=0,normalJitter=0;
    int normalShape=2,modeSeeds=0;
    bool modeOpen=false;
    float motionPrior=0,motionRidge=.0001f,motionExponent=.5f;
    bool gauge=false;
    float unit=1;
    float3 up{};
    int contrastBins=0,contrastLevel=2;
    bool contrastWarp=false;
    float contrastMin=18.f,contrastGain=.18f,contrastCost=.06f;
    int sweep=0;
    float smooth=1.f;
    int samples=16,sources=5;
    int patch=3,weakLevel=2,probeRadius=3;
    bool anchorPack=false;
    int anchorFit=0,anchorFoot=0;
    int anchor=0,anchorLevel=3,anchorSpace=5;
    float anchorTol=.008f,anchorBias=0;
    int weakTrials=20,weakPatches=4,weakRounds=1;
    int lean=-1;
    float context=0,contrast=4.f;
    int contextStep=1;
    cudaTextureObject_t overview=0;
    int refine=1,fineViews=2,children=2,fineSearch=1,fineSpace=2;
    int sight=0,sightGrid=5;
    int finish=0,finishLevel=1,partners=0;
    int threads=12,writer=1;
    int fuseViews=31,minViews=2,coherence=2;
    float pixelGate=2.f,depthGate=.006f,normalGate=.5f,voteGate=.25f,similar=.008f;
    int ownership=1;
    bool correction=false;

    int support=0,supportViews=1,supportLevel=2;
    float supportScore=.16f;
    int witness=0,witnessSet=3,foreshorten=0;
    float foreshortenMin=.22f;
    float witnessWidth=1.25f,witnessMin=.45f;
    int relief=0;
    float reliefStep=.0025f,reliefSize=.13f,reliefMix=.88f,reliefPrior=.035f,reliefCut=.28f;
    int gridSide=768;
    float gridPitch=.06f,gridWidth=.035f,gridWeight=.15f;
    bool freeTerrain=false;
    int tensor=0,tensorLevel=2,tensorViews=4,tensorPatches=4,tensorRounds=1;
    int tensorOrder=0,tensorFinalists=1;
    float tensorMargin=.025f;
    int sharedLayout=0,sharedMode=0,sharedLevel=2,sharedPlanes=8,sharedViews=4,sharedRounds=1;
    int sharedLuma=0,sharedAnchors=2;
    float sharedMargin=.015f;
    int relaxMode=0,relaxLevel=2,relaxBands=3;
    float relaxSigma=1.4f,relaxData=1.5f,relaxNormal=.18f;
    int curveMode=0,curveLevel=2,curveViews=3,curvePatch=5;
    float curvePower=1,curvePitch=.60f,curveGeo=.10f,curvePrior=.006f;
    int rival=0,rivalLevel=2,rivalSweep=0;
    float rivalWeight=1.f;
    int review=0,reviewViews=4;
    float reviewWide=.8f;
    int tileCheck=0;
    int tileMode=0,tileSize=12,tileLevels=3,tileLevel=2;
    float tileTol=1.f,tileMin=.22f,tileBias=.17f;
    int transfer=0,transferRounds=1,transferLevel=2;
    float transferScore=.10f;
    int polish=0,polishLevel=2,polishViews=3,polishSpace=1,polishSteps=2;
    float polishPrior=1;
    int local=0,localLevel=1,localRadius=12;
    float localWidth=1.f;
    int challenge=0,challengeStep=2;
    float challengeMargin=.04f,challengeBand=.015f;
    int peakWide=3;
    float peakBeta=.15f;
    int peaks=0,peakViews=6,peakStep=4,peakSpace=1,peakRounds=1;
    float peakMix=.9f,peakPitch=1.f,peakPrior=.001f,peakBand=2.f;
    int calibrate=0,calibrateLevel=2,calibrateViews=8,calibrateStride=48,calibrateMin=48;
    float network=0,networkPrior=.25f,lengthPrior=0;
    int optics=0;
    float calibrateGain=.004f,calibrateTransfer=1.f,calibrateRange=0.f;
    int flow=0,flowRounds=3;
    float flowPitch=6.f,flowPrior=.04f,flowCut=.22f,flowAmount=.6f;
    int atlas=0,atlasStride=2;
    float atlasScale=24,atlasPrior=.045f,atlasGate=.75f,atlasAmount=.85f;
    int surfaceEvidence=0,surfaceCandidates=4;
    float surfaceWeight=.4f;
    cudaTextureObject_t surfaceLevels[3]{};
    int band=0,bandPolicy=0,bandViews=4,bandMin=8;
    float bandPeak=.5f,bandOffset=4.f,bandMargin=.035f,bandFloor=.2f;
    bool bandScalar=false;
    int models=0,modelLevel=2,tieViews=8;
    int jet=0,jetStride=8,jetSource=0,jetSteps=8;
    float jetWidth=1.f,jetAmount=1.f,jetRidge=.00001f;
    int poolSize=32768,proposals=1024,tests=4096;
    int consensus=2;
    float envelope=0,clearance=0;
    float appearance=0,histogram=0,colorPrior=.4f,colorGate=.65f;
    float distance=.003f,gate=.8f,modelCost=.22f;

    unsigned seed=437;
    float visibility=0;
    float geometry=.18f;
    float confidence=.08f;
    float tilt=.9f;
    float prior=.1f;
    bool profile=false,ordered=true,verify=false,hold=false;
};
struct Field {
    float4* plane;
    unsigned* views;
    uchar* quality;
    GD void set(int i,float4 p,unsigned mask,int q)const{
        plane[i]=p;views[i]=mask;quality[i]=uchar(q);
    }
};
struct FieldData {
    Buffer<float4> plane;
    Buffer<unsigned> mask;
    Buffer<uchar> q;
    explicit FieldData(size_t n=0):plane(n),mask(n),q(n){}
    Field get()const{return {plane.get(),mask.get(),q.get()};}
};
struct Tiles {
    const uchar* partners;
    int cols,rows,count;
    GD int at(int ref,int x,int y,int j)const{
        return partners[(((ref*rows+(y>>3))*cols+(x>>4))*count+j)];
    }
};
struct Level {
    Geometry g;
    Buffer<Node> nodes;
    cudaArray_t arr=nullptr;
    cudaSurfaceObject_t surface=0;
    Level(const std::vector<View>& scene,int step,bool fp32) {
        auto rows=graph(scene,1<<step);
        nodes.reset(rows.size());nodes.upload(rows.data());
        int s=1<<step;
        g={up(scene[0].cam.width,s),up(scene[0].cam.height,s),int(scene.size()),step,nodes.get(),0};
        auto format=cudaCreateChannelDesc(fp32?32:16,0,0,0,cudaChannelFormatKindFloat);
        CUDA(cudaMalloc3DArray(&arr,&format,make_cudaExtent(g.w,g.h,g.m),cudaArrayLayered|cudaArraySurfaceLoadStore));
        cudaResourceDesc res{};
        res.resType=cudaResourceTypeArray;res.res.array.array=arr;
        cudaTextureDesc td{};td.filterMode=cudaFilterModeLinear;
        td.readMode=cudaReadModeElementType;
        td.addressMode[0]=td.addressMode[1]=cudaAddressModeClamp;
        CUDA(cudaCreateTextureObject(&g.image,&res,&td,nullptr));
        CUDA(cudaCreateSurfaceObject(&surface,&res));
    }
    Level(const Level&)=delete;
    ~Level(){
        if(surface)cudaDestroySurfaceObject(surface);
        if(g.image)cudaDestroyTextureObject(g.image);
        if(arr)cudaFreeArray(arr);
    }
};
struct Runtime {
    using Clock=std::chrono::steady_clock;
    Clock::time_point first=Clock::now(),prev=first;
    bool profile=false;
    void mark(std::string event,int level=-1) {
        CUDA(cudaGetLastError());
        if(!profile)return;
        CUDA(cudaDeviceSynchronize());
        auto now=Clock::now();
        std::cout<<"stage "<<level<<" "<<event<<" "<<std::chrono::duration<double>(now-prev).count()<<std::endl;
        prev=now;
    }
    double total()const{return std::chrono::duration<double>(Clock::now()-first).count();}
};
GD unsigned mix32(unsigned z) {
    z=(z^(z>>16))*0x7feb352du;
    z=(z^(z>>15))*0x846ca68bu;
    return z^(z>>16);
}
struct Random {
    unsigned state;
    GD explicit Random(unsigned start):state(mix32(start)|1u){}
    GD unsigned next(){state^=state<<13;state^=state>>17;state^=state<<5;return state;}
    GD float value(){return float(next()>>8)*0x1p-24f;}
    GD float signedValue(){return 2.f*value()-1.f;}
    GD int index(int n){return __umulhi(next(),unsigned(n));}
};
struct Ray {
    Geometry g;
    int x,y,ref;
    GD int id()const{return g.at(ref,x,y);}
    GD const Node& node()const{return g.nodes[ref];}
    GD const Lens& lens()const{return node().lens;}
    GD float gray()const{return g.gray(ref,x,y);}
    GD float4 read(Field field,int u,int v)const{
        return move(field.plane[g.at(ref,u,v)],x-u,y-v);
    }
    GD float disp(int slot,float rho)const{
        auto& rel=node().link[slot];
        return g.photoScale*rel.sensitivity(rel.project(x,y,rho));
    }
};
GD Ray threadRay(Geometry g) {
    int x=blockIdx.x*blockDim.x+threadIdx.x,y=blockIdx.y*blockDim.y+threadIdx.y;
    return {g,x,y,int(blockIdx.z)};
}
GD int atRank(unsigned mask,int rank) {
    for(int i=0;i<rank && mask;i++)mask&=mask-1;
    return __ffs(mask)-1;
}
GD int clipped(int v,int size){return min(size-1,max(v,0));}
GD float4 lift(float4 p,float dx,float dy){
    p=move(p,dx,dy);p.y*=.5f;p.z*=.5f;
    return p;
}
GD float4 crossProposal(Ray r,Field in,float rho,int slot) {
    if(slot<0)return face(0);
    auto& pair=r.node().link[slot];
    auto h=pair.project(r.x,r.y,rho);
    if(!r.g.contains(h))return face(0);
    auto q=pixel(h);
    int x=clipped(int(q.x+.5f),r.g.w),y=clipped(int(q.y+.5f),r.g.h);
    auto p=in.plane[r.g.at(pair.other,x,y)];
    return transport(pair,p,x,y,r.x,r.y);
}
GD float geom(Ray r,Field data,const Link& link,float3 h){
    if(!r.g.contains(h))return 3;
    auto q=pixel(h);
    int x=clipped(int(q.x+.5f),r.g.w),y=clipped(int(q.y+.5f),r.g.h);
    auto p=data.plane[r.g.at(link.other,x,y)];
    float rho=p.x+(q.x-x)*p.y+(q.y-y)*p.z;
    return fminf(3.f,r.g.photoScale*link.roundtrip(r.x,r.y,h,rho));
}
void proposeContrast(Geometry,Tiles,Field,Settings,Runtime&);
void sweep(Geometry,Tiles,Field,Settings,Runtime&);
void gatherNormals(Geometry,Tiles,Field,Settings,Runtime&);
void initialize(const Geometry&,Tiles,Field,Settings);
void propagate(const Geometry&,Tiles,Field,Field,Settings,int,bool);
void classify(const Geometry&,Tiles,Field,Field,Settings);
void anchorSearch(Geometry,Tiles,Field,Field,Settings,int);
void weak(const Geometry&,Tiles,Field,Field,Settings,int);
void subdivide(const Geometry&,const Geometry&,Field,Field,Settings);
bool support(const std::vector<View>&,const Geometry&,const Geometry&,Tiles,Field,Field,pictures::Pictures&,Settings,Runtime&);
void verifyModels(Geometry,Tiles,Field,Field,Settings,Runtime&);
void challengeModels(Geometry,Field,Field,Settings,Runtime&,const std::vector<std::unique_ptr<Level>>&);
void refinePeaks(Geometry,Field,Settings,Runtime&,const std::vector<std::unique_ptr<Level>>&);
void calibrate(std::vector<std::unique_ptr<Level>>&,const std::vector<View>&,Geometry,Field,Settings,Runtime&);
void tensorScan(Geometry,Tiles,Field,Field,Settings,int);
void sharedScan(Geometry,Tiles,Field,Field,Settings,int);
void relax(Geometry,Tiles,Field,Field,pictures::Pictures&,Settings,Runtime&);
void refineCurve(Geometry,Tiles,Field,Field,Settings,Runtime&);
void compareSearches(Geometry,Geometry,Tiles,Field,Field,Field,Settings);
void review(Geometry,Geometry,Geometry,Tiles,Field,Field,Settings);
void regionFit(Geometry,Tiles,Field,Field,pictures::Pictures&,Settings,Runtime&);
void forwardTransfer(Geometry,Tiles,Field,Field,pictures::Pictures&,Settings,Runtime&);
void polish(Geometry,Tiles,Field,Field,Settings);
void localFit(Geometry,Tiles,Field,Field,Settings,Runtime&);
void expand(const Geometry&,const Geometry&,Tiles,Field,Field,pictures::Pictures&,Settings,Runtime&,const std::string&,height::Plan);
void parallelCloud(const Geometry&,FieldData&,pictures::Pictures&,const std::string&,Settings,Runtime&);
void finalCloud(const std::vector<View>&,const Geometry&,FieldData&,pictures::Pictures&,const std::string&,Settings,Runtime&,cloud::Preparation&);
}
