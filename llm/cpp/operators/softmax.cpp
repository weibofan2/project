#include "softmax.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

// 输入输出为 FP32 X/Y[R,S]；沿最后一维做稳定Softmax，接受-Inf掩码，全屏蔽行输出0。
// 指数暂存为float，求和使用double，返回float；使用公共标准数学函数。

void softmax(unsigned R, unsigned S, const float *x, float *y)
{
    if (!x || !y || !R || !S)
        throw std::invalid_argument("Invalid Softmax arguments");
#pragma omp parallel for schedule(static)
    for (int r = 0; r < static_cast<int>(R); ++r)
    {
        size_t offset = size_t(r) * S;
        float maximum = -std::numeric_limits<float>::infinity();
        for (unsigned s = 0; s < S; ++s)
            maximum = std::max(maximum, x[offset + s]);
        std::vector<float> exponentials(S);
        double sum = 0;
        for (unsigned s = 0; s < S; ++s)
        {
            exponentials[s] = std::isfinite(maximum) ? std::exp(x[offset + s] - maximum) : 0.f;
            sum += exponentials[s];
        }
        for (unsigned s = 0; s < S; ++s)
            y[offset + s] = sum ? float(exponentials[s] / sum) : 0.f;
    }
}
