#include "l2norm.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>

void l2norm(unsigned R,unsigned D,float epsilon,const float* x,
            const float* gamma,const float* beta,float* y)
{
    if(!x||!y||!R||!D||!std::isfinite(epsilon)||epsilon<=0)
        throw std::invalid_argument("Invalid L2Norm arguments");
    #pragma omp parallel for schedule(static)
    for(int r=0;r<static_cast<int>(R);++r){
        const size_t offset=size_t(r)*D;
        double sum_sq=0;
        for(unsigned d=0;d<D;++d)sum_sq+=double(x[offset+d])*x[offset+d];
        const float denominator=std::max(float(std::sqrt(sum_sq)),epsilon);
        for(unsigned d=0;d<D;++d){
            float value=x[offset+d]/denominator;
            if(gamma)value*=gamma[d];
            if(beta)value+=beta[d];
            y[offset+d]=value;
        }
    }
}
