#include "silu.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

// 输入和输出均为连续 FP32 数组 X/Y[N]；逐元素执行一元运算。
// 计算 value/(1.f+std::exp(-value))；使用标准数学函数，最终类型转换由Python完成。

void silu(size_t N, const float *x, float *y)
{
    if (!x || !y || !N)
        throw std::invalid_argument("Invalid silu arguments");
#pragma omp parallel for schedule(static) if (N > 65536)
    for (int64_t i = 0; i < static_cast<int64_t>(N); ++i)
    {
        float value = x[i];
        y[i] = value / (1.f + std::exp(-value));
    }
}
