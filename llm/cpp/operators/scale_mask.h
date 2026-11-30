#pragma once
#include <cstddef>
#include <cstdint>

// 输入输出为 FP32 X/Y[B,H,T,S]；先乘scale再加因果掩码，S=past+T，past=-1时关闭掩码。
// 被屏蔽位置写入-Inf；浮点格式转换由Python调用方负责。
void scale_mask(unsigned B, unsigned H, unsigned T, unsigned S, float scale, int past,
                const float *x, float *y);
