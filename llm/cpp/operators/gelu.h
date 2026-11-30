#pragma once
#include <cstddef>
#include <cstdint>

// 输入和输出均为连续 FP32 数组 X/Y[N]；逐元素执行一元运算。
// 计算精确 GELU：0.5f*value*(1.f+std::erf(value*0.7071067811865475f))；使用标准数学函数。
// 最终数据类型转换由 Python 完成。
void gelu(size_t N, const float *x, float *y);
