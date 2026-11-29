#include "kernel.h"
#include <stdio.h>

int main(void)
{
    static float x[QKV_SEQ][QKV_IN];
    static uint8_t weight[QKV_OUT][QKV_IN];
    static float bias[QKV_OUT];
    static float q[QKV_HEADS][QKV_SEQ][QKV_HEAD_DIM];
    static float k[QKV_HEADS][QKV_SEQ][QKV_HEAD_DIM];
    static float v[QKV_SEQ][QKV_WIDTH];

    const float sw = 0.03084169328212738f;
    const uint8_t zw = 121;

    const char *paths[] = {"input.bin", "weight.bin", "bias.bin"};
    void *buffers[] = {x, weight, bias};
    const size_t sizes[] = {sizeof x, sizeof weight, sizeof bias};

    for (unsigned i = 0; i < 3; ++i) {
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

    qkv_linear((const float (*)[QKV_IN])x,
                (const uint8_t (*)[QKV_IN])weight, sw, zw, bias, q, k, v);

    const char *outputs[] = {"q.bin", "k.bin", "v.bin"};
    const void *data[] = {q, k, v};
    const size_t bytes[] = {sizeof q, sizeof k, sizeof v};

    for (unsigned i = 0; i < 3; ++i) {
        FILE *file = fopen(outputs[i], "wb");
        if (!file) {
            perror(outputs[i]);
            return 1;
        }
        size_t count = fwrite(data[i], 1, bytes[i], file);
        int status = fclose(file);
        if (count != bytes[i] || status != 0) {
            fprintf(stderr, "Failed to write %s\n", outputs[i]);
            return 1;
        }
    }

    printf("input=float32[128,560], weight=uint8[1536,560] (out,in)\n");
    printf("Q=[4,128,128], K=[4,128,128], V=[128,512]\n");
    printf("Q[0][0][0]=%.9g, K[0][0][0]=%.9g, V[0][0]=%.9g\n",
           (double)q[0][0][0], (double)k[0][0][0], (double)v[0][0]);
    printf("saved q.bin, k.bin, v.bin: %zu bytes each\n", sizeof q);
    return 0;
}
