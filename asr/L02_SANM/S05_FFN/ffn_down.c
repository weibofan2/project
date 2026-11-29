#include "ffn_down.h"
#include "../S02_QKVLinear/gemm_u8.h"
#include "../S02_QKVLinear/quantize_u8.h"

void ffn_down(const float x[FFN_DOWN_SEQ][FFN_DOWN_IN],
              const uint8_t weight[FFN_DOWN_OUT][FFN_DOWN_IN],
              float weight_scale, uint8_t weight_zero_point,
              const float bias[FFN_DOWN_OUT],
              const float residual[FFN_DOWN_SEQ][FFN_DOWN_OUT],
              float output[FFN_DOWN_SEQ][FFN_DOWN_OUT])
{
    uint8_t aq[FFN_DOWN_SEQ * FFN_DOWN_IN];
    float scale;
    uint8_t zero_point;

    quantize_u8(&x[0][0], FFN_DOWN_SEQ * FFN_DOWN_IN, aq, &scale, &zero_point);

    const GemmOutput target = { .layout = GEMM_LINEAR, .y = &output[0][0] };
    gemm_u8(FFN_DOWN_SEQ, FFN_DOWN_OUT, FFN_DOWN_IN, aq, &weight[0][0],
            zero_point, weight_zero_point, scale, weight_scale, bias, &target);

    for (unsigned t = 0; t < FFN_DOWN_SEQ; ++t)//残差
        for (unsigned c = 0; c < FFN_DOWN_OUT; ++c)
            output[t][c] = residual[t][c] + output[t][c];
}
