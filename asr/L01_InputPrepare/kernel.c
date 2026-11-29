#include "kernel.h"

void k1(float x[K1_FRAMES][K1_DIM], unsigned frames,float task[K1_TASKS][K1_DIM], float position[K1_SEQ][K1_DIM],float u[K1_SEQ][K1_DIM], char mask[K1_SEQ])
{
    for (unsigned s = 0; s < K1_SEQ; ++s) {
        float *source = s < K1_TASKS ? task[s] : x[s - K1_TASKS];
        mask[s] = (char)(s < frames + K1_TASKS);

        for (unsigned c = 0; c < K1_DIM; ++c) {
            float scaled = source[c] * 22.627416610717773f;
            u[s][c] = scaled + position[s][c];
        }
    }
}