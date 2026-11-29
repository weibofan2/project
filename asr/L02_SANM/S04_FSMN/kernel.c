#include "kernel.h"

void fsmn(const float v[FSMN_SEQ][FSMN_DIM],
           const float weight[FSMN_DIM][FSMN_TAPS], unsigned mask_start,
           float output[FSMN_SEQ][FSMN_DIM])
{
    for (unsigned t = 0; t < FSMN_SEQ; ++t) {//输出位置t
        for (unsigned c = 0; c < FSMN_DIM; ++c) {//通道c
            if (t >= mask_start) {
                output[t][c] = 0.0f;
                continue;
            }

            float acc = 0.0f;
            for (unsigned r = 0; r < FSMN_TAPS; ++r) {//11
                int src = (int)t + (int)r - FSMN_PAD;//输入对应的行
                if (src >= 0 && src < (int)mask_start)
                    acc += weight[c][r] * v[src][c];
            }
            output[t][c] = acc + v[t][c];
        }
    }
}
