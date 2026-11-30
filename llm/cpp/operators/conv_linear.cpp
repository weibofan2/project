#include "conv_linear.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

// mode=0 为二维卷积：输入 x[B,C,H,W]、weight[O,C/G,KH,KW]、bias[O]，输出 y[B,O,OH,OW]。
// mode=1 为线性层：原生参数 B=R，表示展平的输入行数；C/O 分别为输入/输出特征数。
// 线性层使用 x[R,C]、weight[O,C]、y[R,O]；空间、卷积核、步长和膨胀均为1，padding=0、G=1。
// 所有缓冲区均为连续行主序 FP32；输入和输出不能重叠，bias 可以为空。
// 输出高度 OH=(H+2PH-DH(KH-1)-1)/SH+1，宽度同理；调用方负责核对输出形状。
// FP16 模型张量在调用前及返回后由 PyTorch 转换类型。
// 本文件内部实现分块点积循环，不依赖项目中的私有 GEMM 库。

namespace
{
// 文件内部的数值实现，不是外部依赖或项目私有工具库。
// 将 [O,C] 权重一次整理为输入特征/输出通道块，供所有输入行重复使用。
void blocked_matmul(unsigned R, unsigned C, unsigned O, const float *x, const float *weight,
                    const float *bias, float *y)
{
    const unsigned BO = 32, BR = 8;
#pragma omp parallel for schedule(static)
    for (int block = 0; block < static_cast<int>((O + BO - 1) / BO); ++block)
    {
        unsigned o0 = unsigned(block) * BO, no = std::min(BO, O - o0);
        std::vector<float> tile(size_t(C) * BO, 0.f);
        for (unsigned c = 0; c < C; ++c)
            for (unsigned o = 0; o < no; ++o)
                tile[size_t(c) * BO + o] = weight[size_t(o0 + o) * C + c];
        for (unsigned r0 = 0; r0 < R; r0 += BR)
        {
            unsigned nr = std::min(BR, R - r0);
            float acc[BR][BO] = {};
            for (unsigned c = 0; c < C; ++c)
                for (unsigned r = 0; r < nr; ++r)
                {
                    float value = x[size_t(r0 + r) * C + c];
                    for (unsigned o = 0; o < no; ++o)
                        acc[r][o] += value * tile[size_t(c) * BO + o];
                }
            for (unsigned r = 0; r < nr; ++r)
                for (unsigned o = 0; o < no; ++o)
                    y[size_t(r0 + r) * O + o0 + o] = acc[r][o] + (bias ? bias[o0 + o] : 0.f);
        }
    }
}
} // 匿名命名空间结束。
void conv_linear(unsigned B, unsigned C, unsigned H, unsigned W, unsigned O, unsigned KH,
                 unsigned KW, unsigned SH, unsigned SW, unsigned PH, unsigned PW, unsigned DH,
                 unsigned DW, unsigned G, const float *x, const float *weight, const float *bias,
                 float *y, int mode)
{
    if (!x || !weight || !y || !B || !C || !H || !W || !O || !KH || !KW || !SH || !SW || !DH ||
        !DW || !G || C % G || O % G || (mode != 0 && mode != 1))
        throw std::invalid_argument("Invalid ConvLinear arguments");
    if (mode == 1)
    {
        if (H != 1 || W != 1 || KH != 1 || KW != 1 || SH != 1 || SW != 1 || PH || PW || DH != 1 ||
            DW != 1 || G != 1)
            throw std::invalid_argument("Linear expects default pointwise parameters");
        blocked_matmul(B, C, O, x, weight, bias, y);
        return;
    }
    if (H + 2 * PH < DH * (KH - 1) + 1 || W + 2 * PW < DW * (KW - 1) + 1)
        throw std::invalid_argument("Empty convolution output");
    unsigned OH = (H + 2 * PH - DH * (KH - 1) - 1) / SH + 1,
             OW = (W + 2 * PW - DW * (KW - 1) - 1) / SW + 1;
    unsigned CI = C / G, CO = O / G, K = CI * KH * KW;
    for (unsigned b = 0; b < B; ++b)
        for (unsigned g = 0; g < G; ++g)
            for (unsigned start = 0; start < OH * OW; start += 32)
            {
                unsigned count = std::min(32u, OH * OW - start);
                std::vector<float> patches(size_t(count) * K), out(size_t(count) * CO);
                for (unsigned r = 0; r < count; ++r)
                    for (unsigned c = 0; c < CI; ++c)
                        for (unsigned kh = 0; kh < KH; ++kh)
                            for (unsigned kw = 0; kw < KW; ++kw)
                            {
                                int ih = int(((start + r) / OW) * SH + kh * DH) - int(PH),
                                    iw = int(((start + r) % OW) * SW + kw * DW) - int(PW);
                                patches[size_t(r) * K + (c * KH + kh) * KW + kw] =
                                    ih >= 0 && ih < int(H) && iw >= 0 && iw < int(W)
                                        ? x[((size_t(b) * C + g * CI + c) * H + ih) * W + iw]
                                        : 0.f;
                            }
                blocked_matmul(count, K, CO, patches.data(), weight + size_t(g) * CO * K,
                               bias ? bias + g * CO : nullptr, out.data());
                for (unsigned r = 0; r < count; ++r)
                    for (unsigned o = 0; o < CO; ++o)
                        y[(size_t(b) * O + g * CO + o) * OH * OW + start + r] =
                            out[size_t(r) * CO + o];
            }
}
