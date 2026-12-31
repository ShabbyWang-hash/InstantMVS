// The geometric-consistency texture of every peer remains live after
// leaving a reference. Only the next visit to that same reference reads
// its normals, labels, selected views and plane depths. Keep overflow maps
// in host memory between native visits. All transfers are lossless.
#pragma once
#include "common.h"
#include <memory>
namespace idpe {
struct Overflow {
    std::unique_ptr<float4[]> normals;
    std::unique_ptr<uchar[]> state;
    std::unique_ptr<unsigned[]> views;
    size_t size=0;
    void save(const MapOwner& d) {
        if(!size) {
            size=d.plane.size();
            normals.reset(new float4[size]);state.reset(new uchar[size]);views.reset(new unsigned[size]);
        }
        if(size!=d.plane.size() || size!=d.state.size() || size!=d.views.size())
            throw std::runtime_error("Wrong image size in map transfer");
        d.plane.read(normals.get());d.state.read(state.get());d.views.read(views.get());
    }
    void load(MapOwner& d,bool final=false) const {
        if(!size)throw std::runtime_error("Missing saved state");
        d.plane.reset(size);d.state.reset(size);d.views.reset(final?0:size);
        d.plane.upload(normals.get());d.state.upload(state.get());
        if(!final)d.views.upload(views.get());
    }
};
// 'resident' means permanent native references. One extra workspace is
// reused by all other cameras. Restore after destroying the scale scratch
// and texture resources, before starting ordered fusion.
struct Window {
    int first;
    MapOwner slot;
    std::vector<Overflow> host;
    Window(int resident,int count):
      first(resident?std::min(resident,count):count),host(count-first){}
    void arrange(std::vector<MapOwner>& d,int i,MapOwner&& current){
        if(i<first)d[i]=std::move(current);
        else{
            host[i-first].save(current);
            d[i]=MapOwner();
            if(!slot.plane.size())slot=std::move(current);
        }
    }
    void fetch(std::vector<MapOwner>& d,int i){
        if(i<first)return;
        host[i-first].load(slot);
        std::swap(slot,d[i]);
    }
    void store(std::vector<MapOwner>& d,int i){
        if(i<first)return;
        std::swap(slot,d[i]);host[i-first].save(slot);
    }
    void restore(std::vector<MapOwner>& d) {
        if(host.empty())return;
        slot=MapOwner();
        for(int i=0;i<first;i++)d[i].views.reset();
        for(int i=0;i<int(host.size());i++){
            host[i].load(d[i+first],true);
            host[i]=Overflow();
        }
    }
};
}
