#include "merge_heads.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

// 输入 FP32 X[B,H,T,D] 转为 Y[B,T,H*D]；这是拆分注意力头的逆操作。

void merge_heads(unsigned B, unsigned H, unsigned T, unsigned D, const float *x, float *y)
{
    if (!x || !y || !B || !T || !H || !D)
        throw std::invalid_argument("Invalid MergeHeads arguments");
    for (unsigned b = 0; b < B; ++b)
        for (unsigned h = 0; h < H; ++h)
            for (unsigned t = 0; t < T; ++t)
                std::memcpy(y + ((size_t(b) * T + t) * H + h) * D,
                            x + ((size_t(b) * H + h) * T + t) * D, size_t(D) * sizeof(float));
}
