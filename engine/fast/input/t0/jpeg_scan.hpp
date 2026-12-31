#pragma once
#include <array>
#include <string>
#include <stdexcept>
#include <cstdint>
#include <cstring>
#include <vector>
#include <algorithm>
namespace entropy {
using u8 = uint8_t; using u32 = uint32_t;
struct Unsupported : std::runtime_error {
    using std::runtime_error::runtime_error;
};
static void check(bool ok,const char* what) {
    if(!ok) throw Unsupported(std::string("Baseline JPEG: ")+what);
}
struct Frame {
    int width=0,height=0;
    std::array<u8,64> q[2]{};
    std::array<std::vector<u8>,4> huff;
    size_t first=0,length=0;
    int mcus()const {return ((width+15)/16)*((height+15)/16);}
};
inline Frame parse(const u8* input,size_t n){
    Frame out;
    check(n>=4 && input[0]==255 && input[1]==216,"invalid signature");
    size_t m=2;
    auto get16=[](const u8* p){return (p[0]<<8)|p[1];};
    for(;;){
        check(m+4<=n && input[m]==255,"missing marker");
        u8 type=input[m+1];
        int len=get16(input+m+2);
        check(len>=2 && m+2u+len<=n,"invalid marker length");
        const u8* p=input+m+4;
        int k=len-2;
        m+=2+len;
        if(type==0xc0){
            check(k==15 && p[0]==8 && p[5]==3 && p[6]==1 && p[7]==0x22 && p[8]==0 &&
                p[9]==2 && p[10]==0x11 && p[11]==1 && p[12]==3 && p[13]==0x11 && p[14]==1,
                "expect baseline 8-bit interleaved 4:2:0");
            out.width=get16(p+3); out.height=get16(p+1);
        }else if(type==0xc4){
            while(k>0){
                check(k>=17 && !(p[0]&~0x11),"invalid Huffman table");
                int id=(p[0]&1)*2+(p[0]>>4);
                int bytes=17;
                for(int i=1;i<=16;++i)bytes+=p[i];
                check(bytes<=k && bytes<=273,"invalid Huffman lengths");
                out.huff[id].assign(p+1,p+bytes);
                k-=bytes;p+=bytes;
            }
        }else if(type==0xdb){
            while(k>0){
                check(k>=65 && p[0]<2,"invalid quantization table");
                std::copy(p+1,p+65,out.q[p[0]].begin());
                k-=65;p+=65;
            }
        }else if(type==0xda){
            static constexpr u8 scan[]={3,1,0,2,17,3,17,0,63,0};
            check(k==10 && !std::memcmp(scan,p,k) && out.width && out.height,"invalid scan");
            for(auto& h:out.huff)check(!h.empty(),"missing table");
            for(auto& q:out.q)for(u8 a:q)check(a!=0,"zero quantizer");
            out.first=m;
            out.length=n-m;
            return out;
        }else check(type==0xfe || (type>=0xe0 && type<=0xef),"unsupported marker");
    }
}
constexpr int LUT=16;
struct Tables {
    std::vector<u32> t,duo;
    explicit Tables(const Frame& f,bool pair=false,bool wide=false):t(4<<LUT,0){
        if(pair)duo.resize(t.size());
        for(int j=0;j<4;++j){
            auto const& h=f.huff[j];int code=0,at=16;
            for(int length=1;length<=16;++length){
                code*=2;
                for(int num=0;num<h[length-1];++num,++code){
                    check(code<(1<<length)-1 && at<int(h.size()),"overfull Huffman table");
                    int symbol=h[at++],amp=symbol&15,run=symbol>>4;
                    check((j&1)?(amp<=10 && (amp||run==15||run==0)):(symbol<=11),"invalid code");
                    int count=1<<(LUT-length),base=(j<<LUT)+code*count;
                    int delta=((j&1)&&symbol==0)?64:run+1;
                    u32 spec=(length+amp)|(amp<<5)|(delta<<9);
                    std::fill(t.begin()+base,t.begin()+base+count,spec);
                }
            }
        }
        // The low half contains one exact symbol. The high half carries
        // a speculative group of consecutive codes, all fully determined
        // by this prefix. The walk only takes a group that fits entirely
        // within its segment and one 8x8 block. Recovery uses singles.
        for(int j=0;j<4;++j){
            for(u32 prefix=0;prefix<(1u<<LUT);++prefix){
                u32& word=t[(j<<LUT)+prefix];
                if(!word)continue;
                if(pair)duo[(j<<LUT)+prefix]=word;
                u32 length=word&31,delta=word>>9;
                if(delta==64 || length>=LUT)continue;
                if(pair){
                    // A second AC symbol is guaranteed when its entire code
                    // lies in this prefix. Its amplitude may use later bits
                    // from the same 32-bit reservoir.
                    u32 offset=(prefix<<length)&((1u<<LUT)-1);
                    u32 next=t[((j|1)<<LUT)+offset]&65535u;
                    if(next && length+(next&31)-((next>>5)&15)<=LUT)
                        duo[(j<<LUT)+prefix]|=next<<16;
                }
                // The amplitude of the final symbol need not be visible:
                // a synchronization pass needs its width only. Mark a final
                // EOB in an unused bit and require space for the entire
                // preceding group plus at least one further coefficient.
                u32 tail=0;
                while(length<LUT){
                    u32 off=(prefix<<length)&((1u<<LUT)-1);
                    u32 next=t[((j|1)<<LUT)+off]&65535u;
                    u32 width=(next&31)+length;
                    if(!next || width-(wide?((next>>5)&15):0)>LUT)break;
                    if(wide && (next>>9)==64 && delta<64){
                        ++delta;length=width;tail=32;break;
                    }
                    if((next>>9)+delta>64)break;
                    length+=next&31;
                    delta+=next>>9;
                }
                word|=(length|tail|(delta<<9))<<16;
            }
        }
    }
};
// Remove the zero following each 0xff entropy byte, excluding the final EOI.
static size_t copy_scan(u8* dest,const u8* src,size_t length){
    check(length>2 && src[length-1]==217 && src[length-2]==255,"invalid EOI");
    size_t n=length-2,at=0,used=0;
    while(at<n) {
        auto p=static_cast<const u8*>(std::memchr(src+at,255,n-at));
        size_t count=(p?size_t(p+1-src):n)-at;
        std::memcpy(dest+used,src+at,count);
        at+=count;used+=count;
        if(p){check(at<n && src[at]==0,"invalid stuffing or restart marker");++at;}
    }
    return used;
}
}
