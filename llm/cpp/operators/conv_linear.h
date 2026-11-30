#pragma once
#include <cstddef>
#include <cstdint>

// mode=0 为二维卷积：输入 x[B,C,H,W]、weight[O,C/G,KH,KW]、bias[O]，输出 y[B,O,OH,OW]。
// mode=1 为线性层：原生参数 B=R，表示展平的输入行数；C/O 分别为输入/输出特征数。
// 线性层使用 x[R,C]、weight[O,C]、y[R,O]；空间、卷积核、步长和膨胀均为1，padding=0、G=1。
// 所有缓冲区均为连续行主序 FP32；输入和输出不能重叠，bias 可以为空。
// 输出高度 OH=(H+2PH-DH(KH-1)-1)/SH+1，宽度同理；调用方负责核对输出形状。
// FP16 模型张量在调用前及返回后由 PyTorch 转换类型。
// 本文件内部实现分块点积循环，不依赖项目中的私有 GEMM 库。
void conv_linear(unsigned B, unsigned C, unsigned H, unsigned W, unsigned O, unsigned KH,
                 unsigned KW, unsigned SH, unsigned SW, unsigned PH, unsigned PW, unsigned DH,
                 unsigned DW, unsigned G, const float *x, const float *weight, const float *bias,
                 float *y, int mode);
