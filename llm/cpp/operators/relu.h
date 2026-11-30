#pragma once
#include <cstddef>
#include <cstdint>

// 输入和输出均为连续 FP32 数组 X/Y[N]；逐元素执行一元运算。
// 计算 std::max(value,0.f)；使用标准 C++ 运算，最终类型转换由 Python 完成。
void relu(size_t N, const float *x, float *y);
