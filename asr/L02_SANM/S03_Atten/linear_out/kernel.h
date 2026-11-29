#ifndef ATTN_LINEAR_OUT_KERNEL_H
#define ATTN_LINEAR_OUT_KERNEL_H

#include <stdint.h>

enum {
    LINEAR_OUT_SEQ = 128,
    LINEAR_OUT_IN = 512,
    LINEAR_OUT_OUT = 512
};

/* 通用输出投影，seq、in_dim、out_dim 均须大于 0。
 * x=[seq,in_dim]，weight=[out_dim,in_dim] (out,in)，y=[seq,out_dim]。
 * 各数组连续存放，y 须与输入及权重分离。
 */
void linear_out_dim(unsigned seq, unsigned in_dim, unsigned out_dim,
                     const float *x, const uint8_t *weight,
                     float weight_scale, uint8_t weight_zero_point,
                     const float *bias, float *y);

void linear_out(const float x[LINEAR_OUT_SEQ][LINEAR_OUT_IN],
                const uint8_t weight[LINEAR_OUT_OUT][LINEAR_OUT_IN],
                float weight_scale, uint8_t weight_zero_point,
                const float bias[LINEAR_OUT_OUT],
                float y[LINEAR_OUT_SEQ][LINEAR_OUT_OUT]);

#endif
