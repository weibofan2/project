#include "ffn_up.h"
#include "../S02_QKVLinear/gemm_u8.h"
#include "../S02_QKVLinear/quantize_u8.h"

void ffn_up(const float x[FFN_UP_SEQ][FFN_UP_IN],
            const uint8_t weight[FFN_UP_OUT][FFN_UP_IN],
            float weight_scale, uint8_t weight_zero_point,
            const float bias[FFN_UP_OUT],
            float output[FFN_UP_SEQ][FFN_UP_OUT])
{
    uint8_t aq[FFN_UP_SEQ * FFN_UP_IN];
    float scale;
    uint8_t zero_point;

    quantize_u8(&x[0][0], FFN_UP_SEQ * FFN_UP_IN, aq, &scale, &zero_point);

    const GemmOutput target = { .layout = GEMM_LINEAR, .y = &output[0][0] };
    gemm_u8(FFN_UP_SEQ, FFN_UP_OUT, FFN_UP_IN, aq, &weight[0][0],
            zero_point, weight_zero_point, scale, weight_scale, bias, &target);

    for (unsigned t = 0; t < FFN_UP_SEQ; ++t)//relu
        for (unsigned c = 0; c < FFN_UP_OUT; ++c)
            if (output[t][c] < 0.0f)
                output[t][c] = 0.0f;
}
