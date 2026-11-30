#include "gelu.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

// 输入和输出均为连续 FP32 数组 X/Y[N]；逐元素执行一元运算。
// 计算精确 GELU：0.5f*value*(1.f+std::erf(value*0.7071067811865475f))；使用标准数学函数。
// 最终数据类型转换由 Python 完成。

void gelu(size_t N, const float *x, float *y)
{
    if (!x || !y || !N)
        throw std::invalid_argument("Invalid gelu arguments");
#pragma omp parallel for schedule(static) if (N > 65536)
    for (int64_t i = 0; i < static_cast<int64_t>(N); ++i)
    {
        float value = x[i];
        y[i] = 0.5f * value * (1.f + std::erf(value * 0.7071067811865475f));
    }
}
