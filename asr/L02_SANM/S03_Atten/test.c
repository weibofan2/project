#include <stdio.h>
#include "kernel.h"
#include "linear_out/kernel.h"

int main(void)
{
    static float q[ATTN_HEADS][ATTN_SEQ][ATTN_DIM];
    static float k[ATTN_HEADS][ATTN_SEQ][ATTN_DIM];
    static float v[ATTN_SEQ][ATTN_WIDTH];
    static float context[ATTN_SEQ][ATTN_WIDTH];
    static uint8_t weight[LINEAR_OUT_OUT][LINEAR_OUT_IN];
    static float bias[LINEAR_OUT_OUT];
    static float output[LINEAR_OUT_SEQ][LINEAR_OUT_OUT];
    float weight_scale;
    uint8_t weight_zero_point;
    unsigned mask_start = 87;

    const char *paths[] = {
        "../S02_QKVLinear/q.bin",
        "../S02_QKVLinear/k.bin",
        "../S02_QKVLinear/v.bin",
        "linear_out/weight.bin",
        "linear_out/bias.bin",
        "linear_out/weight_scale.bin",
        "linear_out/weight_zero_point.bin"
    };
    void *buffers[] = {q, k, v, weight, bias, &weight_scale, &weight_zero_point};
    const size_t sizes[] = {
        sizeof q, sizeof k, sizeof v, sizeof weight, sizeof bias,
        sizeof weight_scale, sizeof weight_zero_point
    };
    for (unsigned i = 0; i < sizeof paths / sizeof paths[0]; ++i) {
        FILE *file = fopen(paths[i], "rb");
        if (!file) {
            perror(paths[i]);
            return 1;
        }
        size_t count = fread(buffers[i], 1, sizes[i], file);
        fclose(file);
        if (count != sizes[i]) {
            fprintf(stderr, "Incomplete input: %s\n", paths[i]);
            return 1;
        }
    }

    attention((const float (*)[ATTN_SEQ][ATTN_DIM])q,
              (const float (*)[ATTN_SEQ][ATTN_DIM])k,
              (const float (*)[ATTN_WIDTH])v, mask_start, context);
    linear_out((const float (*)[LINEAR_OUT_IN])context,
               (const uint8_t (*)[LINEAR_OUT_IN])weight,
               weight_scale, weight_zero_point, bias, output);

    FILE *file = fopen("output.bin", "wb");
    if (!file) {
        perror("output.bin");
        return 1;
    }
    size_t count = fwrite(output, sizeof output, 1, file);
    int status = fclose(file);
    if (count != 1 || status != 0) {
        fputs("Failed to write output.bin\n", stderr);
        return 1;
    }

    printf("Q/K=[4,128,128], V=[128,512], context=[128,512]\n");
    printf("mask_start=%u: keys [0,%u) valid; [%u,128) masked\n",
           mask_start, mask_start, mask_start);
    printf("context[0][0]=%.9g, context[4][0]=%.9g\n",
           (double)context[0][0], (double)context[4][0]);
    printf("linear_out=[%d,%d], weight_scale=%.9g, weight_zero_point=%u\n",
           LINEAR_OUT_SEQ, LINEAR_OUT_OUT, (double)weight_scale,
           (unsigned)weight_zero_point);
    printf("output[0][0]=%.9g, output[4][0]=%.9g\n",
           (double)output[0][0], (double)output[4][0]);
    printf("saved output.bin (after linear_out): %zu bytes\n", sizeof output);
    return 0;
}
