#include "rope.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

// 输入 FP32 X[B,H,T,D]、cosine/sine[B,T,D]，输出两组 FP32 乘积，形状均为[B,H,T,D]。
// rotated_sine=rotate_half(X)*sin；前后两半配对旋转，不采用奇偶交错。
// 调用方将两组乘积相加；FP16模型的适配层先用PyTorch分别舍入，再求和。
// 可复用的乘积计算核，不包含模型专用的舍入或格式转换逻辑。

void rope(unsigned B, unsigned H, unsigned T, unsigned D, const float *x, const float *cosine,
          const float *sine, float *x_cosine, float *rotated_sine)
{
    if (!x || !cosine || !sine || !x_cosine || !rotated_sine || !B || !H || !T || !D || D % 2)
        throw std::invalid_argument("Invalid RoPE arguments");
#pragma omp parallel for schedule(static)
    for (int r = 0; r < static_cast<int>(B * H * T); ++r)
    {
        unsigned b = unsigned(r) / (H * T), t = unsigned(r) % T;
        size_t offset = size_t(r) * D, table = (size_t(b) * T + t) * D;
        for (unsigned d = 0; d < D / 2; ++d)
        {
            float a = x[offset + d], v = x[offset + d + D / 2];
            x_cosine[offset + d] = a * cosine[table + d];
            rotated_sine[offset + d] = -v * sine[table + d];
            x_cosine[offset + d + D / 2] = v * cosine[table + d + D / 2];
            rotated_sine[offset + d + D / 2] = a * sine[table + d + D / 2];
        }
    }
}
