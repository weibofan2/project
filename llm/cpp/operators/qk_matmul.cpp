#include "qk_matmul.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

// 输入为 FP32 Q[B,HQ,T,D]、K[B,HK,S,D]，输出为 scores[B,HQ,T,S]；要求 HQ%HK=0。
// 直接映射GQA的KV头，不复制KV张量；双精度归约后返回单精度结果。
// 本步不做缩放、掩码或FP16舍入；数据类型边界由调用方明确指定。

void qk_matmul(unsigned B, unsigned HQ, unsigned HK, unsigned T, unsigned S, unsigned D,
               const float *q, const float *k, float *y)
{
    if (!q || !k || !y || !B || !HQ || !HK || HQ % HK || !T || !S || !D)
        throw std::invalid_argument("Invalid QK arguments");
#pragma omp parallel for schedule(static)
    for (int r = 0; r < static_cast<int>(B * HQ * T); ++r)
    {
        unsigned b = unsigned(r) / (HQ * T), h = (unsigned(r) / T) % HQ, kh = h / (HQ / HK);
        size_t qo = size_t(r) * D, ko = (size_t(b) * HK + kh) * S * D;
        for (unsigned s = 0; s < S; ++s)
        {
            double sum = 0;
            for (unsigned d = 0; d < D; ++d)
                sum += double(q[qo + d]) * k[ko + size_t(s) * D + d];
            y[size_t(r) * S + s] = float(sum);
        }
    }
}
