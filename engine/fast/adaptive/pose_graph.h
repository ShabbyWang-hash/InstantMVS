// Convert pair normal equations into one sparse calibrated camera graph.
// A camera increment acts on the left, in its own coordinate system.
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <vector>
#include <stdexcept>
namespace idpe::adaptive::pose_graph {
using Vector=std::array<double,6>;
using Field=std::vector<Vector>;
struct Edge {
    int i,j;
    double D[6][12]{};
    // Relative x and t both rotate by w_j - M w_i. The remaining
    // translation is u_j - M u_i - [t]_x M w_i. M takes i to j.
    Edge(int u,int v,const double* M,const double* t,double base,double ratio):i(u),j(v){
        double skew[9]={0,-t[2],t[1],t[2],0,-t[0],-t[1],t[0],0};
        double len=std::sqrt(t[0]*t[0]+t[1]*t[1]+t[2]*t[2]);
        if(!(len>0))return;
        for(int r=0;r<3;r++){
            D[r][6+r]=1.;
            D[3+r][9+r]=base/len;
            for(int c=0;c<3;c++){
                D[r][c]=-M[3*r+c];
                D[r+3][c+3]=-M[3*r+c]*base/len;
                for(int k=0;k<3;k++)D[r+3][c]-=skew[r*3+k]*M[3*k+c]*ratio/len;
            }
        }
    }
    Vector project(const Field& p)const{
        Vector v{};
        for(int r=0;r<6;r++)for(int k=0;k<6;k++)
            v[r]+=D[r][k]*p[i][k]+D[r][k+6]*p[j][k];
        return v;
    }
};
struct Block {
    double A[6][6]{};
    void cholesky(){
        for(int r=0;r<6;r++)for(int c=0;c<=r;c++){
            double s=A[r][c];
            for(int k=0;k<c;k++)s-=A[r][k]*A[c][k];
            if(c==r){
                if(!(s>0))throw std::runtime_error("invalid camera graph diagonal");
                A[r][c]=std::sqrt(s);
            }else A[r][c]=s/A[c][c];
        }
    }
    Vector inverse(Vector v)const{
        for(int r=0;r<6;r++){
            for(int k=0;k<r;k++)v[r]-=A[r][k]*v[k];
            v[r]/=A[r][r];
        }
        for(int r=5;r>=0;r--){
            for(int k=r+1;k<6;k++)v[r]-=A[k][r]*v[k];
            v[r]/=A[r][r];
        }
        return v;
    }
    void add(const Vector& x,Vector& y)const{
        for(int r=0;r<6;r++)for(int c=0;c<6;c++)y[r]+=A[r][c]*x[c];
    }
};
struct Connection {int i,j;Block cross;};
inline double dot(const Field& a,const Field& b){
    double s=0;
    for(size_t i=0;i<a.size();i++)for(int k=0;k<6;k++)s+=a[i][k]*b[i][k];
    return s;
}
struct System {
    Field b;
    std::vector<Block> diagonal;
    std::vector<Connection> links;
    System(int n,double ridge):b(n),diagonal(n){
        for(auto& v:diagonal)for(int k=0;k<6;k++)v.A[k][k]=ridge;
    }
    template<class T> void add(const Edge& e,const T* packed){
        // Expand D^T H D locally. Only the off-diagonal block is kept
        // per observed pair. The two on-diagonal blocks are accumulated.
        double A[6][6]{},d[6]{};
        int t=0;
        for(int r=0;r<6;r++){
            for(int c=r;c<6;c++)A[r][c]=A[c][r]=packed[t++];
            d[r]=packed[t++];
        }
        Connection q{e.i,e.j,{}};
        for(int r=0;r<12;r++){
            double a[6]{};
            for(int k=0;k<6;k++){
                b[r<6?e.i:e.j][r%6]+=e.D[k][r]*d[k];
                for(int l=0;l<6;l++)a[l]+=e.D[k][r]*A[k][l];
            }
            for(int c=r;c<12;c++){
                double v=0;
                for(int k=0;k<6;k++)v+=a[k]*e.D[k][c];
                if(r<6 && c>=6){q.cross.A[r][c-6]=v;continue;}
                auto& dst=diagonal[r<6?e.i:e.j];
                dst.A[r%6][c%6]+=v;
                if(r!=c)dst.A[c%6][r%6]+=v;
            }
        }
        links.push_back(q);
    }
    void multiply(const Field& x,Field& y)const{
        for(size_t i=0;i<b.size();i++){
            y[i]={};diagonal[i].add(x[i],y[i]);
        }
        for(const auto& q:links){
            q.cross.add(x[q.j],y[q.i]);
            for(int r=0;r<6;r++)for(int c=0;c<6;c++)y[q.j][c]+=q.cross.A[r][c]*x[q.i][r];
        }
    }
    // Preconditioned conjugate gradients with a 6x6 block per camera.
    // Cost per iteration and storage are linear in views plus graph edges.
    Field solve(int steps=160,double tolerance=1.e-10)const{
        auto factor=diagonal;
        for(auto& a:factor)a.cholesky();
        Field x(b.size()),p=x,z=x,w=x,r=b;
        auto apply=[&](){
            for(size_t i=0;i<b.size();i++)z[i]=factor[i].inverse(r[i]);
            return dot(r,z);
        };
        double norm=apply();
        double stop=norm*tolerance*tolerance;
        p=z;
        for(int j=0;j<steps && norm>stop;j++){
            multiply(p,w);
            double d=dot(p,w);
            if(!(d>0))throw std::runtime_error("invalid camera graph curvature");
            double a=norm/d;
            for(size_t i=0;i<b.size();i++)for(int k=0;k<6;k++){
                x[i][k]+=a*p[i][k];r[i][k]-=a*w[i][k];
            }
            double next=apply(),beta=next/norm;
            for(size_t i=0;i<b.size();i++)for(int k=0;k<6;k++)p[i][k]=z[i][k]+beta*p[i][k];
            norm=next;
        }
        return x;
    }
};
}
