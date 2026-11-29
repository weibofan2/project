#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include "sanm_layer.h"
#include "L02_SANM/module_samn.h"
#include "L02_SANM/S01_Layernorm/kernel.h"
#include "L02_SANM/S05_FFN/ffn_up.h"
#include "L02_SANM/S05_FFN/ffn_down.h"

static int read_bin(const char *path, void *buffer, size_t bytes)
{
    FILE *file = fopen(path, "rb");
    if (!file) {
        perror(path);
        return 1;
    }
    size_t count = fread(buffer, 1, bytes, file);
    int extra = fgetc(file);
    int read_error = ferror(file);
    int status = fclose(file);
    if (count != bytes || extra != EOF || read_error || status != 0) {
        fprintf(stderr, "Invalid input size or read error: %s\n", path);
        return 1;
    }
    return 0;
}

int sanm_layer_forward(float x[SANM_LAYER_SEQ][SANM_LAYER_DIM],
                       const char *weights_dir, unsigned mask_start,
                       float output[SANM_LAYER_SEQ][SANM_LAYER_DIM])
{
    static float norm1_gamma[SANM_LAYER_DIM], norm1_beta[SANM_LAYER_DIM];
    static float norm2_gamma[SANM_LAYER_DIM], norm2_beta[SANM_LAYER_DIM];
    float norm1_epsilon, norm2_epsilon;
    static uint8_t qkv_weight[SAMN_QKV_OUT][SANM_LAYER_DIM];
    static float qkv_bias[SAMN_QKV_OUT];
    static uint8_t out_weight[SAMN_DIM][SAMN_DIM];
    static float out_bias[SAMN_DIM];
    static float fsmn_weight[SAMN_DIM][SAMN_TAPS];
    static uint8_t up_weight[FFN_UP_OUT][FFN_UP_IN];
    static float up_bias[FFN_UP_OUT];
    static uint8_t down_weight[FFN_DOWN_OUT][FFN_DOWN_IN];
    static float down_bias[FFN_DOWN_OUT];
    float qkv_scale, out_scale, up_scale, down_scale;
    uint8_t qkv_zero_point, out_zero_point, up_zero_point, down_zero_point;

    static float normalized[SANM_LAYER_SEQ][SANM_LAYER_DIM];
    static float sanm_output[SANM_LAYER_SEQ][SANM_LAYER_DIM];
    static float residual[SANM_LAYER_SEQ][SANM_LAYER_DIM];
    static float hidden[FFN_UP_SEQ][FFN_UP_OUT];

    if (!x || !weights_dir || !output ||
        mask_start < 1 || mask_start > SANM_LAYER_SEQ) {
        fputs("Input, weights and output must be non-null; mask_start must be in [1,128]\n", stderr);
        return 1;
    }
    const struct {
        const char *name;
        void *buffer;
        size_t bytes;
    } params[] = {
        {"layernorm01/gamma.bin", norm1_gamma, sizeof norm1_gamma},
        {"layernorm01/beta.bin", norm1_beta, sizeof norm1_beta},
        {"layernorm01/epsilon.bin", &norm1_epsilon, sizeof norm1_epsilon},
        {"qkv/weight.bin", qkv_weight, sizeof qkv_weight},
        {"qkv/bias.bin", qkv_bias, sizeof qkv_bias},
        {"qkv/weight_scale.bin", &qkv_scale, sizeof qkv_scale},
        {"qkv/weight_zero_point.bin", &qkv_zero_point, sizeof qkv_zero_point},
        {"linear_out/weight.bin", out_weight, sizeof out_weight},
        {"linear_out/bias.bin", out_bias, sizeof out_bias},
        {"linear_out/weight_scale.bin", &out_scale, sizeof out_scale},
        {"linear_out/weight_zero_point.bin", &out_zero_point, sizeof out_zero_point},
        {"fsmn/weight.bin", fsmn_weight, sizeof fsmn_weight},
        {"layernorm02/gamma.bin", norm2_gamma, sizeof norm2_gamma},
        {"layernorm02/beta.bin", norm2_beta, sizeof norm2_beta},
        {"layernorm02/epsilon.bin", &norm2_epsilon, sizeof norm2_epsilon},
        {"ffn01/weight.bin", up_weight, sizeof up_weight},
        {"ffn01/bias.bin", up_bias, sizeof up_bias},
        {"ffn01/weight_scale.bin", &up_scale, sizeof up_scale},
        {"ffn01/weight_zero_point.bin", &up_zero_point, sizeof up_zero_point},
        {"ffn02/weight.bin", down_weight, sizeof down_weight},
        {"ffn02/bias.bin", down_bias, sizeof down_bias},
        {"ffn02/weight_scale.bin", &down_scale, sizeof down_scale},
        {"ffn02/weight_zero_point.bin", &down_zero_point, sizeof down_zero_point}
    };
    for (unsigned i = 0; i < sizeof params / sizeof params[0]; ++i) {
        char path[1024];
        int length = snprintf(path, sizeof path, "%s/%s", weights_dir, params[i].name);
        if (length < 0 || (size_t)length >= sizeof path) {
            fputs("Weight path is too long\n", stderr);
            return 1;
        }
        if (read_bin(path, params[i].buffer, params[i].bytes))
            return 1;
    }
    const float positive_params[] = {
        norm1_epsilon, norm2_epsilon, qkv_scale, out_scale, up_scale, down_scale
    };
    for (unsigned i = 0; i < sizeof positive_params / sizeof positive_params[0]; ++i) {
        if (!isfinite(positive_params[i]) || positive_params[i] <= 0.0f) {
            fputs("LayerNorm epsilon and weight scales must be finite and positive\n", stderr);
            return 1;
        }
    }

    /* INPUT -> LayerNorm01 -> SANM。 */
    layernorm(SANM_LAYER_SEQ, SANM_LAYER_DIM, norm1_epsilon,
               x, norm1_gamma, norm1_beta, normalized);
    if (samn_module_forward(SANM_LAYER_DIM, &normalized[0][0], &qkv_weight[0][0],
                             qkv_scale, qkv_zero_point, qkv_bias,
                             (const uint8_t (*)[SAMN_DIM])out_weight,
                             out_scale, out_zero_point, out_bias,
                             (const float (*)[SAMN_TAPS])fsmn_weight,
                             mask_start, sanm_output))
        return 1;

    /* 第一处 Add：保留原始输入作为残差。 */
    for (unsigned t = 0; t < SANM_LAYER_SEQ; ++t)
        for (unsigned c = 0; c < SANM_LAYER_DIM; ++c)
            residual[t][c] = x[t][c] + sanm_output[t][c];

    /* LayerNorm02 -> FFN；ffn_down 已完成第二处 Add，残差来自 norm2 之前。 */
    layernorm(SANM_LAYER_SEQ, SANM_LAYER_DIM, norm2_epsilon,
               residual, norm2_gamma, norm2_beta, normalized);
    ffn_up((const float (*)[FFN_UP_IN])normalized,
            (const uint8_t (*)[FFN_UP_IN])up_weight,
            up_scale, up_zero_point, up_bias, hidden);
    ffn_down((const float (*)[FFN_DOWN_IN])hidden,
              (const uint8_t (*)[FFN_DOWN_IN])down_weight,
              down_scale, down_zero_point, down_bias,
              (const float (*)[FFN_DOWN_OUT])residual, output);

    for (unsigned t = 0; t < SANM_LAYER_SEQ; ++t)
        for (unsigned c = 0; c < SANM_LAYER_DIM; ++c)
            if (!isfinite(output[t][c])) {
                fputs("SANM layer produced a non-finite output\n", stderr);
                return 1;
            }

    return 0;
}

int sanm_layer(const char *input_path, const char *weights_dir,
               unsigned mask_start, float output[SANM_LAYER_SEQ][SANM_LAYER_DIM])
{
    static float x[SANM_LAYER_SEQ][SANM_LAYER_DIM];
    if (!input_path) {
        fputs("input_path must be non-null\n", stderr);
        return 1;
    }
    if (read_bin(input_path, x, sizeof x))
        return 1;
    return sanm_layer_forward(x, weights_dir, mask_start, output);
}

#ifndef SANM_LAYER_NO_MAIN
int main(void)
{
    const char *input_path = "L02_SANM/S05_FFN/output.bin";
    const char *weights_dir = "L03_SANM49/01";
    static float output[SANM_LAYER_SEQ][SANM_LAYER_DIM];
    const unsigned mask_start = 87; /* 83 acoustic frames + 4 task positions. */

    if (sanm_layer(input_path, weights_dir, mask_start, output))
        return 1;

    printf("weights: %s\n", weights_dir);
    printf("input: %s\n", input_path);
    printf("computed float32[%d,%d], mask_start=%u, output[0][0]=%.9g\n",
           SANM_LAYER_SEQ, SANM_LAYER_DIM, mask_start, (double)output[0][0]);
    return 0;
}
#endif
