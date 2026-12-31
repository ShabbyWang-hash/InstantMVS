// A shared camera-frame distortion field in the calibrated observation
// model. The graph has the same 6-DoF camera blocks, plus one block for
// the five optical parameters (its unused sixth entry has a ridge only).
#pragma once
#include "pose_graph.h"
namespace idpe::adaptive::optical {
constexpr int count=11,columns=77;
struct Information {
    // First 11 entries of an observation are the six relative pose and
    // five optical coefficients. Last entry is minus the residual.
    double values[columns];
};
struct System {
    pose_graph::System linear;
    int shared;
    std::vector<pose_graph::Block> mixed;
    System(int n,double ridge):linear(n+1,ridge),shared(n),mixed(n){}
    void add(const pose_graph::Edge& e,const Information& terms,
             const std::array<double,3>& tangent,double prior){
        double packed[27],H[6][5]{};
        int t=0,k=0;
        double norm=0;
        for(double a:tangent)norm+=a*a;
        double scale=norm>0 ? prior*prior/norm : 0;
        for(int r=0;r<6;r++){
            for(int c=r;c<6;c++){
                double h=terms.values[t++];
                if(r>=3)h+=scale*tangent[r-3]*tangent[c-3];
                packed[k++]=h;
            }
            for(int c=0;c<5;c++)H[r][c]=terms.values[t++];
            packed[k++]=terms.values[t++];
        }
        linear.add(e,packed);
        for(int r=0;r<5;r++){
            for(int c=r;c<5;c++){
                double a=terms.values[t++];
                linear.diagonal[shared].A[r][c]+=a;
                if(c!=r)linear.diagonal[shared].A[c][r]+=a;
            }
            linear.b[shared][r]+=terms.values[t++];
        }
        for(int v=0;v<12;v++){
            auto& a=mixed[v<6?e.i:e.j].A[v%6];
            for(int r=0;r<6;r++)for(int c=0;c<5;c++)a[c]+=e.D[r][v]*H[r][c];
        }
    }
    pose_graph::Field solve()const{
        auto total=linear;
        for(int i=0;i<shared;i++)total.links.push_back({i,shared,mixed[i]});
        return total.solve(320);
    }
};
}
