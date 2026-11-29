#include <math.h>
#include <stdio.h>
#include "../S01_Layernorm/kernel.h"

int main(void)
{
    enum { SEQ = 128, DIM = 512 };
    static float x[SEQ][DIM];
    static float gamma[DIM];
    static float beta[DIM];
    static float output[SEQ][DIM];
    float epsilon;

    const char *paths[] = {
        "../samn_module_output.bin",
        "../Layernorm512/gamma.bin",
        "../Layernorm512/beta.bin",
        "../Layernorm512/epsilon.bin"
    };
    void *buffers[] = {x, gamma, beta, &epsilon};
    const size_t sizes[] = {sizeof x, sizeof gamma, sizeof beta, sizeof epsilon};

    for (unsigned i = 0; i < sizeof paths / sizeof paths[0]; ++i) {
        FILE *file = fopen(paths[i], "rb");
        if (!file) {
            perror(paths[i]);
            return 1;
        }
        size_t count = fread(buffers[i], 1, sizes[i], file);
        int extra = fgetc(file);
        int read_error = ferror(file);
        int status = fclose(file);
        if (count != sizes[i] || extra != EOF || read_error || status != 0) {
            fprintf(stderr, "Invalid input size or read error: %s\n", paths[i]);
            return 1;
        }
    }

    if (!isfinite(epsilon) || epsilon <= 0.0f) {
        fputs("epsilon must be finite and greater than 0\n", stderr);
        return 1;
    }

    layernorm(SEQ, DIM, epsilon, x, gamma, beta, output);

    const char *output_path = "input.bin";
    FILE *file = fopen(output_path, "wb");
    if (!file) {
        perror(output_path);
        return 1;
    }
    size_t count = fwrite(output, 1, sizeof output, file);
    int status = fclose(file);
    if (count != sizeof output || status != 0) {
        fprintf(stderr, "Failed to write %s\n", output_path);
        return 1;
    }

    printf("LayerNorm: float32[%d,%d], epsilon=%.9g\n", SEQ, DIM, (double)epsilon);
    printf("output[0][0]=%.9g\n", (double)output[0][0]);
    printf("saved %s: %zu bytes\n", output_path, sizeof output);
    return 0;
}
