#include "embedding.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

// 输入为 INT64 ids[R]、FP32 weight[V,C]，输出为 FP32 Y[R,C]；使用标准 memcpy 整行复制。
// 索引须满足 0<=ids<V；Python 输入的前缀维度由调用方展平，返回后再恢复。

void embedding(unsigned R, unsigned V, unsigned C, const int64_t *ids, const float *weight,
               float *y)
{
    if (!ids || !weight || !y || !R || !V || !C)
        throw std::invalid_argument("Invalid Embedding arguments");
    for (unsigned r = 0; r < R; ++r)
        if (ids[r] < 0 || ids[r] >= V)
            throw std::invalid_argument("Token ID out of range");
    for (unsigned r = 0; r < R; ++r)
        std::memcpy(y + size_t(r) * C, weight + size_t(ids[r]) * C, size_t(C) * sizeof(float));
}
