#pragma once
#include <cstddef>
#include <cstdint>

// 输入为 FP32 x[B,C,T]、weight[O,C/groups,K]、可选 bias[O]，输出为 y[B,O,OT]。
// 输出长度 OT=(T+2padding-dilation(K-1)-1)/stride+1；采用连续行主序布局。
// 独立的一维卷积算子，仅使用标准库，不调用 Conv2d 或项目私有矩阵乘库。
void conv1d(unsigned B, unsigned C, unsigned T, unsigned O, unsigned K, unsigned stride,
            unsigned padding, unsigned dilation, unsigned groups, const float *x,
            const float *weight, const float *bias, float *y);
