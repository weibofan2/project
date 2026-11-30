#pragma once
#include <cstddef>
#include <cstdint>

// 输入为 FP32 Q[B,HQ,T,D]、K[B,HK,S,D]，输出为 scores[B,HQ,T,S]；要求 HQ%HK=0。
// 直接映射GQA的KV头，不复制KV张量；双精度归约后返回单精度结果。
// 本步不做缩放、掩码或FP16舍入；数据类型边界由调用方明确指定。
void qk_matmul(unsigned B, unsigned HQ, unsigned HK, unsigned T, unsigned S, unsigned D,
               const float *q, const float *k, float *y);
