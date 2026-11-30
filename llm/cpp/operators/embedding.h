#pragma once
#include <cstddef>
#include <cstdint>

// 输入为 INT64 ids[R]、FP32 weight[V,C]，输出为 FP32 Y[R,C]；使用标准 memcpy 整行复制。
// 索引须满足 0<=ids<V；Python 输入的前缀维度由调用方展平，返回后再恢复。
void embedding(unsigned R, unsigned V, unsigned C, const int64_t *ids, const float *weight,
               float *y);
