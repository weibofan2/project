#ifndef FFN_DOWN_H
#define FFN_DOWN_H

#include <stdint.h>

enum { FFN_DOWN_SEQ = 128, FFN_DOWN_IN = 2048, FFN_DOWN_OUT = 512 };

/* Dynamic U8 Linear + bias + residual; no ReLU.
 * Weight is [out,in]. Residual H is the tensor BEFORE norm2, not its output.
 * Recompute one activation scale/zero_point for the complete FFN1 output.
 * Inputs/parameters finite, scale positive, default round-to-nearest-even.
 * Output must not overlap x, residual or parameters. */
void ffn_down(const float x[FFN_DOWN_SEQ][FFN_DOWN_IN],
              const uint8_t weight[FFN_DOWN_OUT][FFN_DOWN_IN],
              float weight_scale, uint8_t weight_zero_point,
              const float bias[FFN_DOWN_OUT],
              const float residual[FFN_DOWN_SEQ][FFN_DOWN_OUT],
              float output[FFN_DOWN_SEQ][FFN_DOWN_OUT]);

#endif
