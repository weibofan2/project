#include "split_heads.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

// 输入 FP32 X[B,T,H*D] 转为 Y[B,H,T,D]；必须真实转置数据，不能仅修改形状。

void split_heads(unsigned B, unsigned T, unsigned H, unsigned D, const float *x, float *y)
{
    if (!x || !y || !B || !T || !H || !D)
        throw std::invalid_argument("Invalid SplitHeads arguments");
    for (unsigned b = 0; b < B; ++b)
        for (unsigned t = 0; t < T; ++t)
            for (unsigned h = 0; h < H; ++h)
                std::memcpy(y + ((size_t(b) * H + h) * T + t) * D,
                            x + ((size_t(b) * T + t) * H + h) * D, size_t(D) * sizeof(float));
}
