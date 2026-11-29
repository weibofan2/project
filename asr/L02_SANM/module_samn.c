#include <stdio.h>
#include "module_samn.h"
#include "S02_QKVLinear/kernel.h"
#include "S03_Atten/kernel.h"
#include "S03_Atten/linear_out/kernel.h"
#include "S04_FSMN/kernel.h"

int samn_module_forward(unsigned input_dim,
                        const float *x, const uint8_t *qkv_weight,
                        float qkv_scale, uint8_t qkv_zero_point,
                        const float qkv_bias[SAMN_QKV_OUT],
                        const uint8_t linear_out_weight[SAMN_DIM][SAMN_DIM],
                        float linear_out_scale, uint8_t linear_out_zero_point,
                        const float linear_out_bias[SAMN_DIM],
                        const float fsmn_weight[SAMN_DIM][SAMN_TAPS],
                        unsigned mask_start, float output[SAMN_SEQ][SAMN_DIM])
{
    static float q[QKV_HEADS][QKV_SEQ][QKV_HEAD_DIM];
    static float k[QKV_HEADS][QKV_SEQ][QKV_HEAD_DIM];
    static float v[QKV_SEQ][QKV_WIDTH];
    static float context[ATTN_SEQ][ATTN_WIDTH];
    static float projected[LINEAR_OUT_SEQ][LINEAR_OUT_OUT];

    if ((input_dim != 512 && input_dim != 560) ||
        mask_start < 1 || mask_start > SAMN_SEQ) {
        fputs("input_dim must be 512 or 560; mask_start must be in [1,128]\n", stderr);
        return 1;
    }

    qkv_linear_dim(input_dim, x, qkv_weight,
                    qkv_scale, qkv_zero_point, qkv_bias, q, k, v);
    attention((const float (*)[ATTN_SEQ][ATTN_DIM])q,
              (const float (*)[ATTN_SEQ][ATTN_DIM])k,
              (const float (*)[ATTN_WIDTH])v, mask_start, context);
    linear_out((const float (*)[LINEAR_OUT_IN])context, linear_out_weight,
               linear_out_scale, linear_out_zero_point, linear_out_bias, projected);
    fsmn((const float (*)[FSMN_DIM])v, fsmn_weight, mask_start, output);

    for (unsigned t = 0; t < SAMN_SEQ; ++t)
        for (unsigned c = 0; c < SAMN_DIM; ++c)
            output[t][c] = projected[t][c] + output[t][c];
    return 0;
}

int samn_module(const char *input_path,
                const char *qkv_weight_path,
                float qkv_scale,
                uint8_t qkv_zero_point,
                const char *qkv_bias_path,
                const char *linear_out_weight_path,
                float linear_out_scale,
                uint8_t linear_out_zero_point,
                const char *linear_out_bias_path,
                const char *fsmn_weight_path,
                unsigned mask_start, const char *output_path)
{
    static float x[QKV_SEQ][QKV_IN];
    static uint8_t qkv_weight[QKV_OUT][QKV_IN];
    static float qkv_bias[QKV_OUT];
    static uint8_t linear_out_weight[LINEAR_OUT_OUT][LINEAR_OUT_IN];
    static float linear_out_bias[LINEAR_OUT_OUT];
    static float fsmn_weight[FSMN_DIM][FSMN_TAPS];
    static float output[ATTN_SEQ][ATTN_WIDTH];

    const char *paths[] = {
        input_path, qkv_weight_path, qkv_bias_path,
        linear_out_weight_path, linear_out_bias_path, fsmn_weight_path
    };
    void *buffers[] = {
        x, qkv_weight, qkv_bias, linear_out_weight, linear_out_bias, fsmn_weight
    };
    const size_t sizes[] = {
        sizeof x, sizeof qkv_weight, sizeof qkv_bias,
        sizeof linear_out_weight, sizeof linear_out_bias, sizeof fsmn_weight
    };
    for (unsigned i = 0; i < sizeof paths / sizeof paths[0]; ++i) {
        FILE *file = fopen(paths[i], "rb");
        if (!file) {
            perror(paths[i]);
            return 1;
        }
        size_t count = fread(buffers[i], 1, sizes[i], file);
        int status = fclose(file);
        if (count != sizes[i] || status != 0) {
            fprintf(stderr, "Failed to read %s\n", paths[i]);
            return 1;
        }
    }

    if (samn_module_forward(QKV_IN, &x[0][0], &qkv_weight[0][0],
                             qkv_scale, qkv_zero_point, qkv_bias,
                             (const uint8_t (*)[SAMN_DIM])linear_out_weight,
                             linear_out_scale, linear_out_zero_point, linear_out_bias,
                             (const float (*)[SAMN_TAPS])fsmn_weight,
                             mask_start, output))
        return 1;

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
    return 0;
}

/* 与 sanm_layer.c 联合编译时定义 SAMN_MODULE_NO_MAIN。 */
#ifndef SAMN_MODULE_NO_MAIN
int main(void)
{
    const float qkv_scale = 0.03084169328212738f;
    const uint8_t qkv_zero_point = 121;
    const float linear_out_scale = 0.04231211915612221f;
    const uint8_t linear_out_zero_point = 128;
    const unsigned mask_start = 87;

    int status = samn_module(SAMN_INPUT_PATH, SAMN_QKV_WEIGHT_PATH,
                             qkv_scale, qkv_zero_point, SAMN_QKV_BIAS_PATH,
                             SAMN_LINEAR_OUT_WEIGHT_PATH,
                             linear_out_scale, linear_out_zero_point,
                             SAMN_LINEAR_OUT_BIAS_PATH,
                             SAMN_FSMN_WEIGHT_PATH, mask_start, SAMN_OUTPUT_PATH);
    if (status != 0)
        return status;

    printf("saved %s: float32[%d,%d], mask_start=%u\n",
           SAMN_OUTPUT_PATH, ATTN_SEQ, ATTN_WIDTH, mask_start);
    return 0;
}
#endif
