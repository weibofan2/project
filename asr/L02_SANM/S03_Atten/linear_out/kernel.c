#include "kernel.h"
#include "../../S02_QKVLinear/quantize_u8.h"
#include "../../S02_QKVLinear/gemm_u8.h"

void linear_out_dim(unsigned seq, unsigned in_dim, unsigned out_dim,
                     const float *x, const uint8_t *weight,
                     float weight_scale, uint8_t weight_zero_point,
                     const float *bias, float *y)
{
    uint8_t aq[seq * in_dim];
    float scale;
    uint8_t zero_point;

    /* 整个输入张量共用一组动态量化参数。 */
    quantize_u8(x, seq * in_dim,
                aq, &scale, &zero_point);

    GemmOutput output = {0};
    output.layout = GEMM_LINEAR;
    output.y = y;

    /* y = dequantize(aq) * dequantize(weight)^T + bias。 */
    gemm_u8(seq, out_dim, in_dim,
             aq, weight, zero_point, weight_zero_point,
             scale, weight_scale, bias, &output);
}

void linear_out(const float x[LINEAR_OUT_SEQ][LINEAR_OUT_IN],
                const uint8_t weight[LINEAR_OUT_OUT][LINEAR_OUT_IN],
                float weight_scale, uint8_t weight_zero_point,
                const float bias[LINEAR_OUT_OUT],
                float y[LINEAR_OUT_SEQ][LINEAR_OUT_OUT])
{
    linear_out_dim(LINEAR_OUT_SEQ, LINEAR_OUT_IN, LINEAR_OUT_OUT,
                     &x[0][0], &weight[0][0], weight_scale, weight_zero_point,
                     bias, &y[0][0]);
}
