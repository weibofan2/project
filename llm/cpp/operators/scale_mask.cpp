#include "scale_mask.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

// 输入输出为 FP32 X/Y[B,H,T,S]；先乘scale再加因果掩码，S=past+T，past=-1时关闭掩码。
// 被屏蔽位置写入-Inf；浮点格式转换由Python调用方负责。

void scale_mask(unsigned B, unsigned H, unsigned T, unsigned S, float scale, int past,
                const float *x, float *y)
{
    if (!x || !y || !B || !H || !T || !S || !std::isfinite(scale) ||
        (past != -1 && (past < 0 || S != unsigned(past) + T)))
        throw std::invalid_argument("Invalid scale/mask arguments");
#pragma omp parallel for schedule(static)
    for (int r = 0; r < static_cast<int>(B * H * T); ++r)
        for (unsigned s = 0; s < S; ++s)
        {
            size_t i = size_t(r) * S + s;
            y[i] = (past >= 0 && s > unsigned(past) + unsigned(r) % T)
                       ? -std::numeric_limits<float>::infinity()
                       : x[i] * scale;
        }
}
