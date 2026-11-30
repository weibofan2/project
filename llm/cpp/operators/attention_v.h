#pragma once
#include <cstddef>
#include <cstdint>

// 输入为 FP32 P[B,HQ,T,S]、V[B,HK,S,D]，输出为 Y[B,HQ,T,D]；要求 HQ%HK=0。
// 使用双精度归约，返回单精度结果；本步不计算 Softmax，不含模型固定参数。
void attention_v(unsigned B, unsigned HQ, unsigned HK, unsigned T, unsigned S, unsigned D,
                 const float *probability, const float *value, float *y);
