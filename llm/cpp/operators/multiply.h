#pragma once
#include <cstddef>
#include <cstdint>

// 输入和输出均为连续 FP32 数组 X/Y[N]，另一个输入为 other[N]；形状相同，不做广播。
// 计算 value * other[i]；使用标准 C++ 运算，最终类型转换由 Python 完成。
void multiply(size_t N, const float *x, const float *other, float *y);
