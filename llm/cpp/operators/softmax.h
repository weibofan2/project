#pragma once
#include <cstddef>
#include <cstdint>

// 输入输出为 FP32 X/Y[R,S]；沿最后一维做稳定Softmax，接受-Inf掩码，全屏蔽行输出0。
// 指数暂存为float，求和使用double，返回float；使用公共标准数学函数。
void softmax(unsigned R, unsigned S, const float *x, float *y);
