#include "kernel.h"
#include "gemm_u8.h"
#include "quantize_u8.h"

void qkv_linear_dim(unsigned input_dim, const float *x, const uint8_t *weight,
                 float weight_scale, uint8_t weight_zero_point,
                 const float bias[QKV_OUT],
                 float q[QKV_HEADS][QKV_SEQ][QKV_HEAD_DIM],
                 float k[QKV_HEADS][QKV_SEQ][QKV_HEAD_DIM],
                 float v[QKV_SEQ][QKV_WIDTH])
{
    uint8_t aq[QKV_SEQ * input_dim];
    float scale;
    uint8_t za;

    /* One activation scale/zero_point for the complete input tensor. */
    quantize_u8(x, QKV_SEQ * input_dim, aq, &scale, &za);

    GemmOutput output = {0};

    output.layout = GEMM_QKV;
    output.q = &q[0][0][0];
    output.k = &k[0][0][0];
    output.v = &v[0][0];
    output.heads = QKV_HEADS;
    output.head_dim = QKV_HEAD_DIM;
    output.q_scale = 0.0883883461356163f;

    gemm_u8(QKV_SEQ, QKV_OUT, input_dim, aq, weight,
            za, weight_zero_point, scale, weight_scale, bias, &output);
}

void qkv_linear(const float x[QKV_SEQ][QKV_IN],
                 const uint8_t weight[QKV_OUT][QKV_IN],
                 float weight_scale, uint8_t weight_zero_point,
                 const float bias[QKV_OUT],
                 float q[QKV_HEADS][QKV_SEQ][QKV_HEAD_DIM],
                 float k[QKV_HEADS][QKV_SEQ][QKV_HEAD_DIM],
                 float v[QKV_SEQ][QKV_WIDTH])
{
    qkv_linear_dim(QKV_IN, &x[0][0], &weight[0][0],
                    weight_scale, weight_zero_point, bias, q, k, v);
}
