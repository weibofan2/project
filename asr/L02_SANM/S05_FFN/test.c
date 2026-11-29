#include <stdio.h>
#include "ffn_up.h"
#include "ffn_down.h"

int main(void)
{
    static float x[FFN_UP_SEQ][FFN_UP_IN];
    static float residual[FFN_DOWN_SEQ][FFN_DOWN_OUT];
    static uint8_t up_weight[FFN_UP_OUT][FFN_UP_IN];
    static float up_bias[FFN_UP_OUT];
    static uint8_t down_weight[FFN_DOWN_OUT][FFN_DOWN_IN];
    static float down_bias[FFN_DOWN_OUT];
    static float hidden[FFN_UP_SEQ][FFN_UP_OUT];
    static float output[FFN_DOWN_SEQ][FFN_DOWN_OUT];
    float up_scale, down_scale;
    uint8_t up_zero_point, down_zero_point;

    const char *paths[] = {
        "input.bin",
        "../samn_module_output.bin",
        "data/up/weight.bin", "data/up/weight_scale.bin",
        "data/up/weight_zero_point.bin", "data/up/bias.bin",
        "data/down/weight.bin", "data/down/weight_scale.bin",
        "data/down/weight_zero_point.bin", "data/down/bias.bin"
    };
    void *buffers[] = {
        x, residual, up_weight, &up_scale, &up_zero_point, up_bias,
        down_weight, &down_scale, &down_zero_point, down_bias
    };
    const size_t sizes[] = {
        sizeof x, sizeof residual, sizeof up_weight, sizeof up_scale,
        sizeof up_zero_point, sizeof up_bias, sizeof down_weight,
        sizeof down_scale, sizeof down_zero_point, sizeof down_bias
    };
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
        if (count != sizes[i] || extra != EOF || read_error || status) {
            fprintf(stderr, "Invalid input size or read error: %s\n", paths[i]);
            return 1;
        }
    }

    ffn_up((const float (*)[FFN_UP_IN])x,
            (const uint8_t (*)[FFN_UP_IN])up_weight,
            up_scale, up_zero_point, up_bias, hidden);

    ffn_down((const float (*)[FFN_DOWN_IN])hidden,
              (const uint8_t (*)[FFN_DOWN_IN])down_weight,
              down_scale, down_zero_point, down_bias,
              (const float (*)[FFN_DOWN_OUT])residual, output);

    const char *output_path = "output.bin";
    FILE *file = fopen(output_path, "wb");
    if (!file) {
        perror(output_path);
        return 1;
    }
    size_t count = fwrite(output, 1, sizeof output, file);
    int status = fclose(file);
    if (count != sizeof output || status) {
        fprintf(stderr, "Failed to write %s\n", output_path);
        return 1;
    }
    printf("saved %s: %zu bytes\n", output_path, sizeof output);
    return 0;
}
