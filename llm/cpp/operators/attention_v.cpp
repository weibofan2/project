#include "attention_v.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

// 输入为 FP32 P[B,HQ,T,S]、V[B,HK,S,D]，输出为 Y[B,HQ,T,D]；要求 HQ%HK=0。
// 使用双精度归约，返回单精度结果；本步不计算 Softmax，不含模型固定参数。

void attention_v(unsigned B, unsigned HQ, unsigned HK, unsigned T, unsigned S, unsigned D,
                 const float *probability, const float *value, float *y)
{
    if (!probability || !value || !y || !B || !HQ || !HK || HQ % HK || !T || !S || !D)
        throw std::invalid_argument("Invalid AttentionV arguments");
#pragma omp parallel for schedule(static)
    for (int r = 0; r < static_cast<int>(B * HQ * T); ++r)
    {
        unsigned b = unsigned(r) / (HQ * T), h = (unsigned(r) / T) % HQ, kh = h / (HQ / HK);
        size_t vo = (size_t(b) * HK + kh) * S * D;
        for (unsigned d = 0; d < D; ++d)
        {
            double sum = 0;
            for (unsigned s = 0; s < S; ++s)
                sum += double(probability[size_t(r) * S + s]) * value[vo + size_t(s) * D + d];
            y[size_t(r) * D + d] = float(sum);
        }
    }
}
