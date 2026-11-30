#include "relu.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

// 输入和输出均为连续 FP32 数组 X/Y[N]；逐元素执行一元运算。
// 计算 std::max(value,0.f)；使用标准 C++ 运算，最终类型转换由 Python 完成。

void relu(size_t N, const float *x, float *y)
{
    if (!x || !y || !N)
        throw std::invalid_argument("Invalid relu arguments");
#pragma omp parallel for schedule(static) if (N > 65536)
    for (int64_t i = 0; i < static_cast<int64_t>(N); ++i)
    {
        float value = x[i];
        y[i] = std::max(value, 0.f);
    }
}
