#include "conv1d.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

// 输入为 FP32 x[B,C,T]、weight[O,C/groups,K]、可选 bias[O]，输出为 y[B,O,OT]。
// 输出长度 OT=(T+2padding-dilation(K-1)-1)/stride+1；采用连续行主序布局。
// 独立的一维卷积算子，仅使用标准库，不调用 Conv2d 或项目私有矩阵乘库。

void conv1d(unsigned B, unsigned C, unsigned T, unsigned O, unsigned K, unsigned stride,
            unsigned padding, unsigned dilation, unsigned groups, const float *x,
            const float *weight, const float *bias, float *y)
{
    if (!x || !weight || !y || !B || !C || !T || !O || !K || !stride || !dilation || !groups ||
        C % groups || O % groups || T + 2 * padding < dilation * (K - 1) + 1)
        throw std::invalid_argument("Invalid Conv1d arguments");
    unsigned OT = (T + 2 * padding - dilation * (K - 1) - 1) / stride + 1, CI = C / groups,
             CO = O / groups;
#pragma omp parallel for schedule(static)
    for (int bo = 0; bo < static_cast<int>(B * O); ++bo)
    {
        unsigned b = unsigned(bo) / O, o = unsigned(bo) % O, g = o / CO;
        for (unsigned t = 0; t < OT; ++t)
        {
            float sum = 0.f;
            for (unsigned c = 0; c < CI; ++c)
                for (unsigned k = 0; k < K; ++k)
                {
                    int input_t = int(t * stride + k * dilation) - int(padding);
                    if (input_t >= 0 && input_t < int(T))
                        sum += x[(size_t(b) * C + g * CI + c) * T + input_t] *
                               weight[(size_t(o) * CI + c) * K + k];
                }
            y[(size_t(b) * O + o) * OT + t] = sum + (bias ? bias[o] : 0.f);
        }
    }
}
