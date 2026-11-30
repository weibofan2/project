#pragma once
#include <cstddef>
#include <cstdint>

// 输入 FP32 X[B,H,T,D]、cosine/sine[B,T,D]，输出两组 FP32 乘积，形状均为[B,H,T,D]。
// rotated_sine=rotate_half(X)*sin；前后两半配对旋转，不采用奇偶交错。
// 调用方将两组乘积相加；FP16模型的适配层先用PyTorch分别舍入，再求和。
// 可复用的乘积计算核，不包含模型专用的舍入或格式转换逻辑。
void rope(unsigned B, unsigned H, unsigned T, unsigned D, const float *x, const float *cosine,
          const float *sine, float *x_cosine, float *rotated_sine);
