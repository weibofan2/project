#include "kernel.h"
#include <math.h>

void layernorm(unsigned m, unsigned dim, float epsilon,
               float x[m][dim], const float gamma[dim],
               const float beta[dim], float y[m][dim])
{
    for (unsigned s = 0; s < m; ++s) {
        float mean = 0.0f;
        for (unsigned c = 0; c < dim; ++c)
            mean += x[s][c];
        mean /= (float) dim;

        float variance = 0.0f;
        for (unsigned c = 0; c < dim; ++c) {
            float centered = x[s][c] - mean;
            variance += centered * centered;
        }
        variance /= (float) dim;
        float invstd = 1.0f / sqrtf(variance + epsilon);

        for (unsigned c = 0; c < dim; ++c) {
            float normalized = (x[s][c] - mean) * invstd;
            float scaled = normalized * gamma[c];
            y[s][c] = scaled + beta[c];
        }
    }
}
