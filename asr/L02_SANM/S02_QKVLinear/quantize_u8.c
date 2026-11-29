#include <math.h>
#include "quantize_u8.h"

void quantize_u8(const float *x, unsigned count, uint8_t *aq,
                 float *scale, uint8_t *zero_point)
{
    float amin = 0.0f, amax = 0.0f;
    for (unsigned i = 0; i < count; ++i) {//min max
        if (x[i] < amin) amin = x[i];
        if (x[i] > amax) amax = x[i];
    }

    float sa = amax == amin ? 1.0f : (amax - amin) / 255.0f;
    float zero = -amin / sa;//浮点0对应整数位置
    if (zero < 0.0f) zero = 0.0f;
    if (zero > 255.0f) zero = 255.0f;
    uint8_t za = (uint8_t)nearbyintf(zero);
    //量化
    for (unsigned i = 0; i < count; ++i) {
        int value = (int)nearbyintf(x[i] / sa) + (int)za;
        if (value < 0) value = 0;
        if (value > 255) value = 255;
        aq[i] = (uint8_t)value;
    }
    *scale = sa;
    *zero_point = za;
}