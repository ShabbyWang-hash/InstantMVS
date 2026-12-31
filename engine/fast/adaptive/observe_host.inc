// Run again on unmodified inputs, after the real pass has committed its
// decisions. The second launch has no write access to the next iteration.
void observeAnchors(Geometry g,Tiles t,Field in,Field actual,Settings s,int iter,const std::string& path){
    using namespace recorded;
    if(path.empty() || s.rival || s.anchorLevel<2 || s.weakRounds!=1)
        throw std::runtime_error("observer requires a single unbranched anchor pass per level >= 2 and --dump");
    Buffer<Record> trace(g.size());
    trace.fill();
    if(s.anchorPack)update<true><<<up(g.size(),4),dim3(32,4)>>>(g,t,in,actual,s,iter,trace.get());
    else update<false><<<up(g.size(),4),dim3(32,4)>>>(g,t,in,actual,s,iter,trace.get());
    CUDA(cudaGetLastError());
    verifyRecord<<<up(g.size(),256),256>>>(g.size(),trace.get());
    CUDA(cudaGetLastError());
    fs::create_directories(path);
    auto prefix=fs::path(path)/std::to_string(g.step);
    std::ofstream f(prefix.string()+".ballots",std::ios::binary);
    f.exceptions(std::ios::badbit|std::ios::failbit);
    std::vector<Record> page(32768);
    unsigned long long errors[4]={},states[6]={};
    for(size_t first=0;first<trace.size();first+=page.size()){
        size_t n=std::min(page.size(),trace.size()-first);
        CUDA(cudaMemcpy(page.data(),trace.get()+first,n*sizeof(Record),cudaMemcpyDeviceToHost));
        for(size_t j=0;j<n;j++){
            auto& x=page[j];
            states[x.status]++;
            errors[0]+=bool(x.mismatch&7);
            errors[1]+=bool(x.mismatch&8);
            errors[2]+=bool(x.mismatch&48);
            errors[3]+=bool(x.mismatch);
        }
        f.write((const char*)page.data(),n*sizeof(Record));
    }
    f.close();
    std::ofstream m(prefix.string()+".tally");
    m.exceptions(std::ios::badbit|std::ios::failbit);
    m<<std::setprecision(12)<<s.unit<<" "<<g.w<<" "<<g.h<<" "<<g.m<<" "<<sizeof(Record);
    for(auto x:states)m<<" "<<x;
    for(auto x:errors)m<<" "<<x;
    m<<'\n';
    m.close();
    std::cout<<"audit "<<g.step<<" rays "<<trace.size()<<" different plane "<<errors[0]
             <<" cost "<<errors[1]<<" masks or flags "<<errors[2]<<" total "<<errors[3]<<std::endl;
}
