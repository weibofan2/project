#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include "L01_InputPrepare/kernel.h"
#include "L02_SANM/module_samn.h"
#include "L02_SANM/S01_Layernorm/kernel.h"
#include "L02_SANM/S03_Atten/linear_out/kernel.h"
#include "L02_SANM/S05_FFN/ffn_up.h"
#include "L02_SANM/S05_FFN/ffn_down.h"
#include "sanm_layer.h"
#include "demo.h"

enum { VOCAB_SIZE = 25055 };

typedef struct {
    const char *name;
    void *buffer;
    size_t bytes;
} ParamFile;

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

static int load_params(const char *model_dir, const char *directory,
                        const ParamFile *params, size_t count)
{
    for (size_t i = 0; i < count; ++i) {
        char path[1024];
        int length = snprintf(path, sizeof path, "%s/%s/%s", model_dir, directory, params[i].name);
        if (length < 0 || (size_t)length >= sizeof path) {
            fputs("Parameter path is too long\n", stderr);
            return 1;
        }
        if (read_bin(path, params[i].buffer, params[i].bytes))
            return 1;
    }
    return 0;
}

#ifndef ASR_DEMO_NO_MAIN
static int read_features(const char *path, float x[K1_FRAMES][K1_DIM], unsigned *frames)
{
    FILE *file = fopen(path, "rb");
    if (!file) {
        perror(path);
        return 1;
    }
    if (fseek(file, 0, SEEK_END) != 0) {
        perror(path);
        fclose(file);
        return 1;
    }
    long length = ftell(file);
    const size_t row_bytes = K1_DIM * sizeof(float);
    if (length <= 0 || (size_t)length % row_bytes != 0 ||
        (size_t)length / row_bytes > K1_FRAMES || fseek(file, 0, SEEK_SET) != 0) {
        fprintf(stderr, "%s must contain float32[T,560], T in [1,%d]\n", path, K1_FRAMES);
        fclose(file);
        return 1;
    }
    memset(x, 0, K1_FRAMES * row_bytes);
    size_t count = fread(x, 1, (size_t)length, file);
    int read_error = ferror(file);
    int status = fclose(file);
    if (count != (size_t)length || read_error || status != 0) {
        fprintf(stderr, "Failed to read %s\n", path);
        return 1;
    }
    *frames = (unsigned)((size_t)length / row_bytes);
    for (unsigned t = 0; t < *frames; ++t)
        for (unsigned c = 0; c < K1_DIM; ++c)
            if (!isfinite(x[t][c])) {
                fputs("Input features must be finite\n", stderr);
                return 1;
            }
    return 0;
}
#endif

/* L02 首层：560 -> 512，不存在跨维度的输入残差。
 * norm1 -> samn_module_forward -> norm2 -> FFN（ffn_down 内包含残差）。
 */
static int run_l02(const char *model_dir, float input[K1_SEQ][K1_DIM], unsigned mask_start,
                    float output[SAMN_SEQ][SAMN_DIM])
{
    static float norm1_gamma[K1_DIM], norm1_beta[K1_DIM];
    static float norm2_gamma[SAMN_DIM], norm2_beta[SAMN_DIM];
    float norm2_epsilon;
    static uint8_t qkv_weight[SAMN_QKV_OUT][K1_DIM];
    static float qkv_bias[SAMN_QKV_OUT];
    static uint8_t out_weight[SAMN_DIM][SAMN_DIM];
    static float out_bias[SAMN_DIM];
    static float fsmn_weight[SAMN_DIM][SAMN_TAPS];
    static uint8_t up_weight[FFN_UP_OUT][FFN_UP_IN];
    static float up_bias[FFN_UP_OUT];
    static uint8_t down_weight[FFN_DOWN_OUT][FFN_DOWN_IN];
    static float down_bias[FFN_DOWN_OUT];
    float out_scale, up_scale, down_scale;
    uint8_t out_zero_point, up_zero_point, down_zero_point;
    static float normalized560[K1_SEQ][K1_DIM];
    static float sanm_output[SAMN_SEQ][SAMN_DIM];
    static float normalized512[SAMN_SEQ][SAMN_DIM];
    static float hidden[FFN_UP_SEQ][FFN_UP_OUT];

    const ParamFile params[] = {
        {"S01_Layernorm/gamma.bin", norm1_gamma, sizeof norm1_gamma},
        {"S01_Layernorm/beta.bin", norm1_beta, sizeof norm1_beta},
        {"S02_QKVLinear/weight.bin", qkv_weight, sizeof qkv_weight},
        {"S02_QKVLinear/bias.bin", qkv_bias, sizeof qkv_bias},
        {"S03_Atten/linear_out/weight.bin", out_weight, sizeof out_weight},
        {"S03_Atten/linear_out/bias.bin", out_bias, sizeof out_bias},
        {"S03_Atten/linear_out/weight_scale.bin", &out_scale, sizeof out_scale},
        {"S03_Atten/linear_out/weight_zero_point.bin", &out_zero_point, sizeof out_zero_point},
        {"S04_FSMN/weight.bin", fsmn_weight, sizeof fsmn_weight},
        {"Layernorm512/gamma.bin", norm2_gamma, sizeof norm2_gamma},
        {"Layernorm512/beta.bin", norm2_beta, sizeof norm2_beta},
        {"Layernorm512/epsilon.bin", &norm2_epsilon, sizeof norm2_epsilon},
        {"S05_FFN/data/up/weight.bin", up_weight, sizeof up_weight},
        {"S05_FFN/data/up/bias.bin", up_bias, sizeof up_bias},
        {"S05_FFN/data/up/weight_scale.bin", &up_scale, sizeof up_scale},
        {"S05_FFN/data/up/weight_zero_point.bin", &up_zero_point, sizeof up_zero_point},
        {"S05_FFN/data/down/weight.bin", down_weight, sizeof down_weight},
        {"S05_FFN/data/down/bias.bin", down_bias, sizeof down_bias},
        {"S05_FFN/data/down/weight_scale.bin", &down_scale, sizeof down_scale},
        {"S05_FFN/data/down/weight_zero_point.bin", &down_zero_point, sizeof down_zero_point}
    };
    if (load_params(model_dir, "L02_SANM", params, sizeof params / sizeof params[0]))
        return 1;
    const float positive_params[] = {norm2_epsilon, out_scale, up_scale, down_scale};
    for (unsigned i = 0; i < sizeof positive_params / sizeof positive_params[0]; ++i)
        if (!isfinite(positive_params[i]) || positive_params[i] <= 0.0f) {
            fputs("L02 epsilon and weight scales must be finite and positive\n", stderr);
            return 1;
        }

    /* 首层 norm1 epsilon 与 QKV 量化标量沿用 L02 测试和 quant_params.txt。 */
    const float qkv_scale = 0.03084169328212738f;
    const uint8_t qkv_zero_point = 121;
    layernorm(K1_SEQ, K1_DIM, 1.0e-5f, input, norm1_gamma, norm1_beta, normalized560);
    if (samn_module_forward(K1_DIM, &normalized560[0][0], &qkv_weight[0][0],
                             qkv_scale, qkv_zero_point, qkv_bias,
                             (const uint8_t (*)[SAMN_DIM])out_weight,
                             out_scale, out_zero_point, out_bias,
                             (const float (*)[SAMN_TAPS])fsmn_weight,
                             mask_start, sanm_output))
        return 1;
    layernorm(SAMN_SEQ, SAMN_DIM, norm2_epsilon,
               sanm_output, norm2_gamma, norm2_beta, normalized512);
    ffn_up((const float (*)[FFN_UP_IN])normalized512,
            (const uint8_t (*)[FFN_UP_IN])up_weight,
            up_scale, up_zero_point, up_bias, hidden);
    ffn_down((const float (*)[FFN_DOWN_IN])hidden,
              (const uint8_t (*)[FFN_DOWN_IN])down_weight,
              down_scale, down_zero_point, down_bias,
              (const float (*)[FFN_DOWN_OUT])sanm_output, output);
    return 0;
}

static int run_norm512(const char *model_dir, const char *directory, float x[SAMN_SEQ][SAMN_DIM],
                        float output[SAMN_SEQ][SAMN_DIM])
{
    float gamma[SAMN_DIM], beta[SAMN_DIM], epsilon;
    const ParamFile params[] = {
        {"gamma.bin", gamma, sizeof gamma},
        {"beta.bin", beta, sizeof beta},
        {"epsilon.bin", &epsilon, sizeof epsilon}
    };
    if (load_params(model_dir, directory, params, sizeof params / sizeof params[0]))
        return 1;
    if (!isfinite(epsilon) || epsilon <= 0.0f) {
        fprintf(stderr, "Invalid LayerNorm epsilon: %s\n", directory);
        return 1;
    }
    layernorm(SAMN_SEQ, SAMN_DIM, epsilon, x, gamma, beta, output);
    return 0;
}

static int run_ctc(const char *model_dir, const float x[SAMN_SEQ][SAMN_DIM],
                    float logits[SAMN_SEQ][VOCAB_SIZE])
{
    static uint8_t weight[VOCAB_SIZE][SAMN_DIM];
    static float bias[VOCAB_SIZE];
    float scale;
    uint8_t zero_point;
    const ParamFile params[] = {
        {"weight.bin", weight, sizeof weight},
        {"bias.bin", bias, sizeof bias},
        {"weight_scale.bin", &scale, sizeof scale},
        {"weight_zero_point.bin", &zero_point, sizeof zero_point}
    };
    if (load_params(model_dir, "L07_CTCLinear", params, sizeof params / sizeof params[0]))
        return 1;
    if (!isfinite(scale) || scale <= 0.0f) {
        fputs("Invalid CTC weight scale\n", stderr);
        return 1;
    }
    /* 复用 S03 输出投影算子，输出维度由 512 改为词表大小 25055。 */
    linear_out_dim(SAMN_SEQ, SAMN_DIM, VOCAB_SIZE, &x[0][0], &weight[0][0],
                     scale, zero_point, bias, &logits[0][0]);
    return 0;
}

/* CTC：合并连续重复 token，再去掉 blank(0)。
 * 例如 [5,5,0,5,6,6,0] -> [5,5,6]。
 * output 容量至少为 count，可与 token_ids 使用同一数组。
 */
static unsigned ctc_decode_token_ids(const unsigned *token_ids, unsigned count,
                                      unsigned *output)
{
    unsigned output_count = 0;
    unsigned previous = 0;
    for (unsigned i = 0; i < count; ++i) {
        unsigned token = token_ids[i];
        if (token != 0 && token != previous)
            output[output_count++] = token;
        previous = token;
    }
    return output_count;
}

int asr_infer_features(const float *data, unsigned frames, const char *model_dir,
                        unsigned *token_ids, unsigned capacity, unsigned *token_count)
{
    if (!data || !model_dir || !token_ids || !token_count ||
        frames < 1 || frames > K1_FRAMES || capacity < frames + K1_TASKS) {
        fputs("Invalid feature input, model directory or token capacity\n", stderr);
        return 1;
    }
    *token_count = 0;
    static float features[K1_FRAMES][K1_DIM];
    static float task[K1_TASKS][K1_DIM];
    static float position[K1_SEQ][K1_DIM];
    static float prepared[K1_SEQ][K1_DIM];
    char mask[K1_SEQ];
    static float buffers[2][SAMN_SEQ][SAMN_DIM];
    float (*current)[SAMN_DIM] = buffers[0];
    float (*next)[SAMN_DIM] = buffers[1];
    static float logits[SAMN_SEQ][VOCAB_SIZE];

    memset(features, 0, sizeof features);
    for (unsigned t = 0; t < frames; ++t)
        for (unsigned c = 0; c < K1_DIM; ++c) {
            float value = data[t * K1_DIM + c];
            if (!isfinite(value)) {
                fputs("Input features must be finite\n", stderr);
                return 1;
            }
            features[t][c] = value;
        }
    const ParamFile input_params[] = {
        {"embedding.bin", task, sizeof task},
        {"position.bin", position, sizeof position}
    };
    if (load_params(model_dir, "L01_InputPrepare", input_params,
                     sizeof input_params / sizeof input_params[0]))
        return 1;
    k1(features, frames, task, position, prepared, mask);
    unsigned mask_start = frames + K1_TASKS;

    if (run_l02(model_dir, prepared, mask_start, current))
        return 1;

    const struct {
        const char *stage;
        unsigned layers;
        const char *norm;
    } stages[] = {{"L03_SANM49", 49, "L04_norm"}, {"L05_SANM20", 20, "L06_norm"}};
    for (unsigned s = 0; s < sizeof stages / sizeof stages[0]; ++s) {
        for (unsigned i = 1; i <= stages[s].layers; ++i) {
            char directory[1024];
            int length = snprintf(directory, sizeof directory, "%s/%s/%02u",
                                   model_dir, stages[s].stage, i);
            if (length < 0 || (size_t)length >= sizeof directory)
                return 1;
            if (sanm_layer_forward(current, directory, mask_start, next))
                return 1;
            float (*swap)[SAMN_DIM] = current;
            current = next;
            next = swap;
        }
        if (run_norm512(model_dir, stages[s].norm, current, next))
            return 1;
        float (*swap)[SAMN_DIM] = current;
        current = next;
        next = swap;
    }

    if (run_ctc(model_dir, (const float (*)[SAMN_DIM])current, logits))
        return 1;
    for (unsigned t = 0; t < SAMN_SEQ; ++t)
        for (unsigned c = 0; c < VOCAB_SIZE; ++c)
            if (!isfinite(logits[t][c])) {
                fputs("Non-finite logits\n", stderr);
                return 1;
            }

    /* 仅对有效位置逐帧 argmax，包含 4 个任务位置，跳过 padding。 */
    for (unsigned t = 0; t < mask_start; ++t) {
        unsigned best = 0;
        for (unsigned c = 1; c < VOCAB_SIZE; ++c)
            if (logits[t][c] > logits[t][best])
                best = c;
        token_ids[t] = best;
    }
    *token_count = ctc_decode_token_ids(token_ids, mask_start, token_ids);
    return 0;
}

#ifndef ASR_DEMO_NO_MAIN
int main(void)
{
    static float features[K1_FRAMES][K1_DIM];
    unsigned frames, token_count;
    unsigned token_ids[SAMN_SEQ];
    if (read_features("fbank.bin", features, &frames) ||
        asr_infer_features(&features[0][0], frames, ".", token_ids, SAMN_SEQ, &token_count))
        return 1;
    printf("token_ids (CTC decoded, count=%u): [", token_count);
    for (unsigned t = 0; t < token_count; ++t)
        printf("%s%u", t == 0 ? "" : ", ", token_ids[t]);
    puts("]");
    return 0;
}
#endif
