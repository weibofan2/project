#pragma once
#include <cstddef>
#include <cstdint>

// 输入和输出均为连续 FP32 数组 X/Y[N]；逐元素执行一元运算。
// 计算 value/(1.f+std::exp(-value))；使用标准数学函数，最终类型转换由Python完成。
void silu(size_t N, const float *x, float *y);
