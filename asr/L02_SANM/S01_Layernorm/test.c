#include "kernel.h"
#include <stdio.h>

int main(void){
    enum { M = 128, DIM = 560 };
    float x[M][DIM];
    float gamma[DIM];
    float beta[DIM];
    float output[M][DIM];
    char *paths[] = {
        "../../L01_InputPrepare/k1_output.bin",
        "gamma.bin",
        "beta.bin"
    };

    void *buffers[] = {x, gamma, beta};
    size_t sizes[] = {sizeof x, sizeof gamma, sizeof beta};

    for (int i = 0; i < 3; ++i) {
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

    layernorm(M, DIM, 1.0e-5f, x, gamma, beta, output);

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

    printf("input=float32[%d,%d], output=float32[%d,%d]\n", M, DIM, M, DIM);
    printf("output[0][0]=%.9g\n", (double)output[0][0]);
    printf("saved output.bin: %zu bytes\n", sizeof output);
    return 0;
}
