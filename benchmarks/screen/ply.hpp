#pragma once
#include <sstream>
#include <string>
#include <fstream>
#include <sys/mman.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
inline std::string ply_header(size_t n) {
    return "ply\nformat binary_little_endian 1.0\nelement vertex "+std::to_string(n)+
        "\nproperty float x\nproperty float y\nproperty float z\nproperty uchar diffuse_blue\nproperty uchar diffuse_green\nproperty uchar diffuse_red\nend_header\n";
}
struct Mapping {
    const unsigned char *data;
    size_t size;
    Mapping(const std::string& file) {
        int fd=open(file.c_str(),O_RDONLY);
        if(fd<0)throw std::runtime_error("Could not open "+file);
        struct stat info;
        if(fstat(fd,&info)||info.st_size<=0){close(fd);throw std::runtime_error("Could not read "+file);}
        size=info.st_size;
        data=(const unsigned char*)mmap(nullptr,size,PROT_READ,MAP_PRIVATE,fd,0);
        close(fd);
        if(data==MAP_FAILED)throw std::runtime_error("Could not map "+file);
    }
    ~Mapping(){munmap((void*)data,size);}
    Mapping(const Mapping&)=delete;
};
struct CloudFile : Mapping {
    size_t offset,count,step;
    CloudFile(const std::string& file,size_t bytes=15):Mapping(file),step(bytes){
        std::string s((const char*)data,std::min(size_t(4096),size));
        auto pos=s.find("element vertex ");
        auto end=s.find("end_header\n");
        if(pos==s.npos||end==s.npos||s.find("format binary_little_endian 1.0")==s.npos)
            throw std::runtime_error("Unexpected binary PLY header "+file);
        count=std::stoull(s.substr(pos+15));
        offset=end+11;
        if(count==0||count>(size-offset)/step||(step==15&&offset+step*count!=size))
            throw std::runtime_error("PLY record count mismatch "+file);
    }
    const unsigned char* vertices()const{return data+offset;}
};
