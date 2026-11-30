#pragma once
#include <cstddef>
#include <cstdint>

// 输入 FP32 X[B,T,H*D] 转为 Y[B,H,T,D]；必须真实转置数据，不能仅修改形状。
void split_heads(unsigned B, unsigned T, unsigned H, unsigned D, const float *x, float *y);
