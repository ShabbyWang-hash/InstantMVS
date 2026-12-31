// Included only in the separate diagnostic translation unit. No request
// coordinates, masks or scanner data are passed to any CUDA kernel.
struct Record {
    // 0..7 transported supports, 8 incumbent, 9 fitted,
    // 10..15 depth / tilt / both / spin / local depth / source.
    // xyz are inverse depth and its first derivatives at this center.
    // w is the actual comparison cost, including the fitted bias.
    float4 candidate[16];
    float4 original;
    float4 committed;
    unsigned initialMask,finalMask;
    int before,after,status,supports,spacing,choice;
    unsigned selected,eligible,mismatch,reserved;
};
static_assert(sizeof(Record)==336);
__global__ void verifyRecord(int count,Record* output){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=count)return;
    auto& r=output[i];
    auto p=r.choice==8?r.original:r.candidate[r.choice];
    if(r.choice!=8)p.w=fmaxf(0,p.w);
    auto q=r.committed;
    int expected=r.choice==8?r.before:min(116,12*r.supports);
    unsigned mask=r.choice==8?r.initialMask:r.selected;
    r.mismatch=(__float_as_uint(p.x)!=__float_as_uint(q.x)) |
               ((__float_as_uint(p.y)!=__float_as_uint(q.y))<<1) |
               ((__float_as_uint(p.z)!=__float_as_uint(q.z))<<2) |
               ((__float_as_uint(p.w)!=__float_as_uint(q.w))<<3) |
               ((expected!=r.after)<<4) | ((mask!=r.finalMask)<<5);
}
