#include "norm.h"

#include <math.h>

void norm(unsigned m, unsigned dim, float epsilon,
          const fp16* x, const float* gamma, const float* beta,
          fp16* y, int norm_type)
{
    const bool layernorm = norm_type == 0;

    for (unsigned s = 0; s < m; ++s) {
        const unsigned offset = s * dim;

        // 第一次遍历：同时统计元素和、平方和。
        float sum = 0.0f;
        float sum_sq = 0.0f;
        for (unsigned c = 0; c < dim; ++c) {
            const float value = x[offset + c];
            if (layernorm)
                sum += value;
            sum_sq += value * value;
        }
        // LayerNorm：E[x²] - E[x]²；RMSNorm：E[x²]，不减均值。
        const float mean = layernorm ? sum / dim : 0.0f;
        const float square_mean = sum_sq / dim - mean * mean;
        const float invstd = 1.0f / sqrtf(square_mean + epsilon);

        // 第二次遍历：归一化、缩放并输出。
        for (unsigned c = 0; c < dim; ++c) {
            const float value = x[offset + c];
            const float normalized = (value - mean) * invstd;
            const float scaled = normalized * gamma[c];
            y[offset + c] = layernorm ? scaled + beta[c] : scaled;
        }
    }
}
