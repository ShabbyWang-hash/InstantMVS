#pragma once
#include <cuda_runtime.h>
#include "jpeg_scan.hpp"
namespace entropy {
struct Entry {
    unsigned from,to,units;
};
struct Job {
    const u32* stream;
    const u32* code;
    Entry* entries;
    u32* prefix;
    u32* status;
    short* coeff;
    int nbytes,units,segs;
    const int* lengths;
    int stride;
    int trial;
    u32* boundaries=nullptr;
    int split=1;
    int shift=0;
    __device__ void select(int id,int size){
        stream+=size_t(id)*stride;
        nbytes=lengths[id];segs=(nbytes+size-1)/size;
    }
};
__global__ void swap_order(const u32* input,u32* output,int n){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n)output[i]=__byte_perm(input[i],0,0x0123);
}
template<int stripe>
__device__ __forceinline__ u32 get(const u32* data,int off){
    unsigned index=(off>>5)*stripe;
    u32 a=data[index],b=data[index+stripe];
    return __funnelshift_l(b,a,off&31);
}
template<bool store,int stripe,bool pair=false,bool record=false>
__device__ Entry walk(const Job j,int k,int size,u32 start,int base,short* coeff,int skip=0,size_t id=0,int stop=0){
    int strideWords=size/4;
    // Cursor in the sequence [Y0,Y1,Y2,Y3,Cb,Cr], made independent
    // of the unknown number of completed units in earlier segments.
    u32 head=(start&31)+skip, pos=start>>5;
    const u32* data=j.stream+(k/stripe)*strideWords*stripe+(k%stripe);
    int end=min(size,j.nbytes-k*size)*8;
    int whole=end;
    if(stop)end=min(end,stop);
    u32 units=0,bad=0,slot=0;
    while(head<end){
        if(store && base+units>=j.units)break;
        u32 code=get<stripe>(data,head);
        u32 index=2*(pos>=256)+((pos&63)!=0);
        u32 value=j.code[(code>>16)|(index<<16)];
        // A trial chunk may start in a wrong state. Reserve a dummy symbol
        // so it can still synchronize. Reject it in the validated pass.
        if(!value){
            bad=1;value=16+(64<<9);
        }
        if constexpr(!store){
            u32 group=value>>16;
            if(group && head+(group&31)<=end && (pos&63)+(group>>9)<=64)
                value=(group&32u)?((64u<<9)|(group&31u)):group;
        }
        u32 partner=pair?value>>16:0;
        value&=65535;
        u32 length=value&31;
        u32 delta=value>>9;
        if constexpr(store){
            unsigned amp=(value>>5)&15;
            bad|=(delta<64 && (pos&63)+delta>64);
            if(amp){
                u32 limit=1u<<amp;
                int raw=(code>>(32-length))&(limit-1);
                int target=(base+units)*384+pos+delta-1;
                int signed_value=raw+(raw*2<limit?1-int(limit):0);
                if(target<j.units*384)coeff[target]=short(signed_value);
            }
        }
        if constexpr(pair){
            // Decode the next coefficient only while the AC context
            // remains unchanged within this exact segment and 8x8 block.
            bool advance=partner && (pos&63)+delta<64 && head+length<end;
            if(advance){
                u32 amp=(partner>>5)&15;
                u32 step=partner>>9;
                length+=partner&31;
                bad|=(step<64 && (pos&63)+delta+step>64);
                if(amp){
                    u32 limit=1u<<amp;
                    int raw=(code>>(32-length))&(limit-1);
                    int target=(base+units)*384+pos+delta+step-1;
                    int signed_value=raw+(raw*2<limit?1-int(limit):0);
                    if(target<j.units*384)coeff[target]=short(signed_value);
                }
                delta+=step;
            }
        }
        head+=length;
        pos+=min(delta,64-(pos&63));
        units+=pos>=384;
        pos=pos>=384?0:pos;
        if constexpr(record){
            // A code or grouped AC run consumes at most 31 bits. Store a
            // local restart as soon as it crosses a fixed bit interval.
            // Only the next-symbol carry and relative count are needed.
            u32 crossed=head>>j.shift;
            if(crossed!=slot && crossed<j.split){
                j.boundaries[id*j.split+crossed]=(units<<14)|(pos<<5)|(head&31);
                slot=crossed;
            }
        }
    }
    if constexpr(store){
        if(end!=whole){
            if(head!=end)bad=1;
        }else if(k+1==j.segs){
            if(base+units!=j.units || pos || head>end || head+7<end)bad=1;
        }else if(head<end && (head+8<=end || base+units!=j.units))bad=1;
        if(end==whole && k+1==j.segs && head<end){
            unsigned fill=end-head;
            if(fill>7 || (get<stripe>(data,head)>>(32-fill))!=(1u<<fill)-1)bad=1;
        }
        if(bad)atomicOr(&j.status[1],1u);
    }
    return {start,(pos<<5)+(head-end),units};
}
// Chunk carries are solved by Jacobi iteration. No partial DC sum
// crosses a chunk boundary at this stage, so only the bit overshoot and
// the index within one 4:2:0 MCU need to converge.
template<int size,int phase,bool record=false>
__global__ void reconcile(Job j,const u32* before,u32* after){
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    int id=blockIdx.y*j.segs+k;
    j.select(blockIdx.y,size);
    if(k>=j.segs)return;
    unsigned carry=phase==0||k==0?0:before[id-1];
    if(phase>=2 && j.entries[id].from==carry){after[id]=before[id];return;}
    // The trial suffix is a prediction only. Phase 1 always decodes
    // every chunk from its beginning. Phase 2 resolves changed carries.
    int skip=(phase==0 && j.trial && k+1<j.segs)?8*(size-j.trial):0;
    Entry e=walk<false,1,false,record>(j,k,size,carry,0,nullptr,skip,id);
    if(phase>=2 && e.to!=before[id])atomicOr(j.status,1u);
    j.entries[id]=e;
    after[id]=e.to;
}
template<int size,bool pair=false>
__global__ void recover(Job j){
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    int id=blockIdx.y*j.segs+k;
    j.select(blockIdx.y,size);
    if(k>=j.segs)return;
    walk<true,1,pair>(j,k,size,j.entries[id].from,j.prefix[id],j.coeff+size_t(blockIdx.y)*j.units*384);
}

// A parent segment is self-synchronizing. The proof of its carry also
// yields restart positions inside the segment. Each interval may therefore
// emit coefficients independently, including in the partially filled tail.
template<int size>
__global__ void recover_intervals(Job j){
    int index=blockIdx.x*blockDim.x+threadIdx.x;
    int k=index/j.split,part=index%j.split;
    size_t id=size_t(blockIdx.y)*j.segs+k;
    j.select(blockIdx.y,size);
    if(k>=j.segs)return;
    int begin=part<<j.shift,limit=min(size,j.nbytes-k*size)*8;
    if(begin>=limit)return;
    const u32* mark=j.boundaries+id*j.split;
    u32 cursor=part?mark[part]:j.entries[id].from;
    int next=(part+1)<<j.shift;
    if(next<limit)next+=mark[part+1]&31;
    else next=0;
    int base=int(j.prefix[id]+(cursor>>14));
    walk<true,1,true>(j,k,size,cursor&16383u,base,j.coeff+size_t(blockIdx.y)*j.units*384,begin,0,next);
}

template<int size>
__global__ void locations(Job j){
    using Scan=cub::BlockScan<unsigned,256>;
    __shared__ typename Scan::TempStorage data;
    unsigned offset=0,first=blockIdx.x*j.segs;
    j.select(blockIdx.x,size);
    for(int base=0;base<j.segs;base+=256){
        unsigned idx=base+threadIdx.x;
        int id=first+idx;
        unsigned x=idx<j.segs?j.entries[id].units:0,local,total;
        Scan(data).ExclusiveSum(x,local,total);
        if(idx<j.segs)j.prefix[id]=offset+local;
        offset+=total;
        __syncthreads();
    }
}
}
