#include <stdio.h>
#include "kernel.h"

int main(void)
{
    static float v[FSMN_SEQ][FSMN_DIM];
    static float weight[FSMN_DIM][FSMN_TAPS];
    static float output[FSMN_SEQ][FSMN_DIM];
    unsigned mask_start = 87;  /* 83 acoustic frames + 4 task positions. */

    const char *paths[] = {
        "../S02_QKVLinear/v.bin",
        "weight.bin"
    };
    void *buffers[] = {v, weight};
    const size_t sizes[] = {sizeof v, sizeof weight};
    for (unsigned i = 0; i < 2; ++i) {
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

    fsmn((const float (*)[FSMN_DIM])v,
          (const float (*)[FSMN_TAPS])weight, mask_start, output);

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

    printf("V=float32[128,512], weight=float32[512,11], output=[128,512]\n");
    printf("mask_start=%u, valid rows=%u, padding rows=%u\n",
           mask_start, mask_start, FSMN_SEQ - mask_start);
    printf("output[4][0]=%.9g, output[86][0]=%.9g, output[87][0]=%.9g\n",
           (double)output[4][0], (double)output[86][0], (double)output[87][0]);
    printf("saved output.bin: %zu bytes\n", sizeof output);
    return 0;
}
