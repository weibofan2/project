#pragma once

// 与同门共享的norm仅定义LayerNorm/RMSNorm，因此L2Norm单独保留。
// x/y为连续FP32[R,D]，epsilon>0，输出x/max(sqrt(sum(x*x)),epsilon)。
// 可选gamma/beta为FP32[D]，为空分别表示1/0。
void l2norm(unsigned R, unsigned D, float epsilon,
            const float* x, const float* gamma, const float* beta, float* y);
