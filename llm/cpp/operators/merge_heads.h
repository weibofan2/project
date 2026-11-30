#pragma once
#include <cstddef>
#include <cstdint>

// 输入 FP32 X[B,H,T,D] 转为 Y[B,T,H*D]；这是拆分注意力头的逆操作。
void merge_heads(unsigned B, unsigned H, unsigned T, unsigned D, const float *x, float *y);
