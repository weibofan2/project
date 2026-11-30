#include "kv_cache.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

// 历史 K/V 为 FP32 [B,H,P,D]（P=0时可省略），新 K/V 为 FP32 [B,H,T,D]。
// 输出为 [B,H,P+T,D]，按序列轴追加到新的连续缓冲；不涉及硬件缓存容量或 RTL 布局。

void kv_cache(unsigned B, unsigned H, unsigned P, unsigned T, unsigned D, const float *past_k,
              const float *past_v, const float *k, const float *v, float *out_k, float *out_v)
{
    if (!k || !v || !out_k || !out_v || !B || !H || !T || !D || (P && (!past_k || !past_v)))
        throw std::invalid_argument("Invalid KV cache arguments");
    for (unsigned bh = 0; bh < B * H; ++bh)
    {
        size_t dest = size_t(bh) * (P + T) * D;
        if (P)
        {
            std::memcpy(out_k + dest, past_k + size_t(bh) * P * D, size_t(P) * D * sizeof(float));
            std::memcpy(out_v + dest, past_v + size_t(bh) * P * D, size_t(P) * D * sizeof(float));
        }
        std::memcpy(out_k + dest + size_t(P) * D, k + size_t(bh) * T * D,
                    size_t(T) * D * sizeof(float));
        std::memcpy(out_v + dest + size_t(P) * D, v + size_t(bh) * T * D,
                    size_t(T) * D * sizeof(float));
    }
}
