#ifndef QKV_LINEAR_KERNEL_H
#define QKV_LINEAR_KERNEL_H

#include <stdint.h>

enum {
    QKV_SEQ = 128,
    QKV_IN = 560,
    QKV_HEADS = 4,
    QKV_HEAD_DIM = 128,
    QKV_WIDTH = 512,
    QKV_OUT = 1536
};

/* x 为连续 [128,input_dim]，weight 为连续 [1536,input_dim]，input_dim > 0。 */
void qkv_linear_dim(unsigned input_dim, const float *x, const uint8_t *weight,
                     float weight_scale, uint8_t weight_zero_point,
                     const float bias[QKV_OUT],
                     float q[QKV_HEADS][QKV_SEQ][QKV_HEAD_DIM],
                     float k[QKV_HEADS][QKV_SEQ][QKV_HEAD_DIM],
                     float v[QKV_SEQ][QKV_WIDTH]);

void qkv_linear(const float x[QKV_SEQ][QKV_IN],
                 const uint8_t weight[QKV_OUT][QKV_IN],
                 float weight_scale, uint8_t weight_zero_point,
                 const float bias[QKV_OUT],
                 float q[QKV_HEADS][QKV_SEQ][QKV_HEAD_DIM],
                 float k[QKV_HEADS][QKV_SEQ][QKV_HEAD_DIM],
                 float v[QKV_SEQ][QKV_WIDTH]);

#endif
