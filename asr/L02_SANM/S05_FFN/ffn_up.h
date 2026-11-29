#ifndef FFN_UP_H
#define FFN_UP_H

#include <stdint.h>

enum { FFN_UP_SEQ = 128, FFN_UP_IN = 512, FFN_UP_OUT = 2048 };

/* Dynamic U8 Linear + bias + ReLU. Weight is [out,in], row-major.
 * Quantize the complete input tensor once. Inputs/parameters must be finite,
 * scale positive, default round-to-nearest-even mode, output disjoint.
 * Files are read by the caller, not inside the compute kernel. */
void ffn_up(const float x[FFN_UP_SEQ][FFN_UP_IN],
            const uint8_t weight[FFN_UP_OUT][FFN_UP_IN],
            float weight_scale, uint8_t weight_zero_point,
            const float bias[FFN_UP_OUT],
            float output[FFN_UP_SEQ][FFN_UP_OUT]);

#endif
