#pragma once
#include <cstddef>
#include <cstdint>

// 历史 K/V 为 FP32 [B,H,P,D]（P=0时可省略），新 K/V 为 FP32 [B,H,T,D]。
// 输出为 [B,H,P+T,D]，按序列轴追加到新的连续缓冲；不涉及硬件缓存容量或 RTL 布局。
void kv_cache(unsigned B, unsigned H, unsigned P, unsigned T, unsigned D, const float *past_k,
              const float *past_v, const float *k, const float *v, float *out_k, float *out_v);
