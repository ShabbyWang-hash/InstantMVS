#pragma once
#include "rig.cuh"
#include <cmath>
// A small correction inside the match graph. Lens coordinates, calibration
// inputs, world frames and the cameras used to emit points do not change.
namespace idpe::adaptive::epi {
AD float3 minus(float3 a,float3 b){return vec(a.x-b.x,a.y-b.y,a.z-b.z);}
AD float3 cross(float3 a,float3 b){return vec(a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x);}
AD float mag(float3 a){return sqrtf(dot3(a,a));}
AD float3 unpack(const Lens& l,float3 h){return vec((h.x-h.z*l.cx)/l.fx,(h.y-h.z*l.cy)/l.fy,h.z);}
AD float3 pack(const Lens& l,float3 h){return vec(l.fx*h.x+l.cx*h.z,l.fy*h.y+l.cy*h.z,h.z);}
AD float3 rotate(float3 w,float3 x){
    // Second-order exponential. Accepted angles are under 0.002 rad.
    auto a=cross(w,x);
    return madd(cross(w,a),.5f,madd(a,1.f,x));
}
constexpr float angleScale=.0005f,shiftScale=.002f;
struct Row {
    float j[6],value,fold;
    AD float residual(const float* q)const{
        float r=value;
        for(int i=0;i<6;i++)r+=q[i]*j[i];
        return r;
    }
};
// Epipolar line for normalized source direction y, rotated reference
// direction x and baseline t, in units of native source pixels.
AD Row observation(float3 x,float3 y,float3 t,const Lens& source,bool turnOnly,int fold){
    auto n=cross(t,x);
    float d=sqrtf(sqr(n.x/source.fx)+sqr(n.y/source.fy));
    if(!(d>1.e-11f))return {};
    auto a=scale3(cross(n,y),angleScale/d);
    auto b=scale3(cross(x,y),turnOnly?0.f:mag(t)*shiftScale/d);
    return {{a.x,a.y,a.z,b.x,b.y,b.z},dot3(n,y)/d,float(fold+1)};
}
struct Model {
    float3 w,delta;
    float before[2],after[2];
    int count[2];
    bool valid;
};
template<typename T> struct Accumulator {
    // Packed upper triangle followed by one rhs per row (6*7/2+6).
    T v[27];
    AD void add(const Row& d,const float* q,float sigma){
        if(!d.fold)return;
        float e=d.residual(q)/sigma;
        float weight=1.f/(1.f+e*e);
        int k=0;
        for(int i=0;i<6;i++){
            T z=T(weight)*d.j[i];
            for(int j=i;j<6;j++)v[k++]+=d.j[j]*z;
            v[k++]-=d.value*z;
        }
    }
    AD bool solve(float* q,float prior=.25f)const{
        // A tiny regularized SPD problem. Use double only for the
        // per-camera factorization, after reduction of all observations.
        double a[6][7];
        int k=0;
        for(int i=0;i<6;i++){
            for(int j=i;j<6;j++)a[i][j]=a[j][i]=v[k++];
            a[i][i]+=prior;
            a[i][6]=v[k++];
        }
        for(int i=0;i<6;i++){
            if(!(a[i][i]>1.e-9))return false;
            for(int j=i+1;j<6;j++){
                double scale=a[j][i]/a[i][i];
                for(int t=i+1;t<=6;t++)a[j][t]-=scale*a[i][t];
            }
        }
        for(int i=5;i>=0;i--){
            double z=a[i][6];
            for(int j=i+1;j<6;j++)z-=a[i][j]*q[j];
            q[i]=float(z/a[i][i]);
        }
        return true;
    }
};
using Equations=Accumulator<double>;
// Convert a fitted relative pose into forward and reverse camera maps.
// The baseline length is deliberately held fixed, since two views cannot
// determine scale. A pair has a single shared geometry in both directions.
AD Link adjusted(const Lens& a,const Lens& b,Link original,Model m){
    Link p=original;
    auto forward=[&](float3 x){return pack(b,rotate(m.w,unpack(b,x)));};
    auto t=unpack(b,p.shift);
    auto next=madd(m.delta,mag(t),rotate(m.w,t));
    next=scale3(next,mag(t)/fmaxf(1e-12f,mag(next)));
    p.shift=pack(b,next);
    p.u=forward(p.u);p.v=forward(p.v);p.origin=forward(p.origin);
    auto inverse=[&](float3 y){
        float3 d=pack(b,rotate(scale3(m.w,-1.f),unpack(b,y)));
        return madd(original.ru,d.x,madd(original.rv,d.y,scale3(original.ro,d.z)));
    };
    p.ru=inverse(vec(1,0,0));p.rv=inverse(vec(0,1,0));p.ro=inverse(vec(0,0,1));
    p.back=scale3(inverse(p.shift),-1.f);
    return p;
}
AD Link reversed(Link p,int ref){
    return {p.ru,p.rv,p.ro,p.back,p.shift,ref,p.base,p.u,p.v,p.origin};
}
// The measured depth is poorly conditioned where the ray nearly
// follows the baseline. Attenuate the proposed adjustment there, and
// optionally on near surfaces where range is already well constrained.
AD float parallax(float3 x,float3 t,float rho,float range){
    float b2=dot3(t,t);
    float r2=dot3(x,x);
    if(!(b2>1.e-14f && r2>0 && rho>0))return 0;
    float lever=clampf(1.f-sqr(dot3(x,t))/(r2*b2),0.f,1.f);
    float gain=range>0 ? fminf(1.f,r2/(b2*sqr(range*rho))):1.f;
    return sqr(lever)*gain;
}
// Re-intersect a calibrated ray with an observed source image location.
struct Transfer {
    float cross=0,power=0;
    AD void add(float2 target,float3 h,float3 t,float trust=1.f){
        float ax=(t.x-target.x*t.z)/h.z,ay=(t.y-target.y*t.z)/h.z;
        float bx=h.x/h.z-target.x,by=h.y/h.z-target.y;
        cross+=trust*(ax*bx+ay*by);power+=ax*ax+ay*ay;
    }
    AD float depth(float rho,float mix)const{
        float d=-mix*cross/fmaxf(power,1.e-8f);
        return fabsf(d)<rho*.025f?rho+d:rho;
    }
};
}
