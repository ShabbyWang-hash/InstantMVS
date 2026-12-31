// A quadratic height polynomial on an arbitrary tangent plane. The world
// unit of height is the normalized scene unit. Tangential coordinates are
// normalized by a common support radius. No image sizes enter the basis.
#pragma once
#include <cmath>
#if defined(__CUDACC__)
#define IDPE_JET __host__ __device__ __forceinline__
#else
#define IDPE_JET inline
#endif
namespace idpe::adaptive::jet {
struct Polynomial {
    float c[6]; // 1, x, y, xx, xy, yy
    float support,scale;
    IDPE_JET float second(float x,float y) const{
        return (c[3]*x+c[4]*y)*x+c[5]*y*y;
    }
    IDPE_JET float operator()(float x,float y)const{
        return c[0]+c[1]*x+c[2]*y+second(x,y);
    }
    IDPE_JET float dx(float x,float y)const{return c[1]+2.f*c[3]*x+c[4]*y;}
    IDPE_JET float dy(float x,float y)const{return c[2]+c[4]*x+2.f*c[5]*y;}
    IDPE_JET bool intersect(float x,float y,float a,float b,float incidence,float limit,float& dt) const{
        // At ray parameter dt, tangential coordinates are (x+a*dt,y+b*dt).
        // Solve A*dt^2-B*dt+C=0 for the branch continuous from zero height.
        float A=second(a,b),C=(*this)(x,y);
        float B=incidence-a*dx(x,y)-b*dy(x,y);
        float D=B*B-4.f*A*C;
        if(!(D>0.f && B*incidence>0.f))return false;
        float den=B+copysignf(sqrtf(D),B);
        if(!(fabsf(den)>1.e-5f))return false;
        dt=2.f*C/den;
        return fabsf(incidence*dt)<limit;
    }
};
// Fifteen spatial monomials through total order four suffice for the 21
// elements of the symmetric normal matrix. Append six height moments.
struct Moment {
    float m[21];
    IDPE_JET void add(float x,float y,float h,float w){
        const float a=x*x,b=x*y,c=y*y;
        const float v[]={1,x,y,a,b,c,x*a,a*y,b*y,c*y,a*a,a*b,a*c,b*c,c*c,h,x*h,y*h,a*h,b*h,c*h};
        for(int j=0;j<21;j++)m[j]+=w*v[j];
    }
    IDPE_JET static int index(int a,int b){
        int order=(a>2?2:a>0)+(b>2?2:b>0);
        int y=(a>2?a-3:a==2)+(b>2?b-3:b==2);
        return order*(order+1)/2+y;
    }
    IDPE_JET Polynomial solve(int count,float ridge)const{
        Polynomial z{};
        if(!(m[0]>=2.f*count))return z;
        // Small regularized Cholesky solve. The mixed-term coefficient is
        // twice the off-diagonal entry of the quadratic form.
        double L[6][6]{},v[6]{};
        for(int j=0;j<count;j++){
            for(int k=0;k<=j;k++){
                double q=m[index(j,k)];
                if(j==k)q+=double(m[0])*ridge*(j==4?.5:1.);
                for(int r=0;r<k;r++)q-=L[j][r]*L[k][r];
                if(j==k){
                    if(!(q>1.e-12))return {};
                    L[j][k]=sqrt(q);
                }else L[j][k]=q/L[k][k];
            }
            double rhs=m[15+j];
            for(int k=0;k<j;k++)rhs-=L[j][k]*v[k];
            v[j]=rhs/L[j][j];
        }
        for(int j=count-1;j>=0;j--){
            double a=v[j];
            for(int k=j+1;k<count;k++)a-=L[k][j]*z.c[k];
            z.c[j]=float(a/L[j][j]);
            if(!(fabsf(z.c[j])<1.e10f))return {};
        }
        z.support=m[0];z.scale=1;
        return z;
    }
};
IDPE_JET float width(int iter){return iter==0?2.f:iter==1?1.5f:iter<4?1.f:.75f;}
}
#undef IDPE_JET
