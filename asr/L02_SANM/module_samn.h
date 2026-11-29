#ifndef MODULE_SAMN_H
#define MODULE_SAMN_H

#include <stdint.h>

enum { SAMN_SEQ = 128, SAMN_DIM = 512, SAMN_QKV_OUT = 1536, SAMN_TAPS = 11 };

/* 内存计算接口：input_dim 支持 512 或 560，x、qkv_weight 按行连续存放。
 * x=[128,input_dim]，qkv_weight=[1536,input_dim] (out,in)。
 * 输出为 Attention 输出投影 + FSMN，不包含 EncoderLayer 的外部残差。
 * 标量直接传值，mask_start 范围 [1,128]；成功返回 0，失败返回 1。
 * 内部静态缓冲区不支持并发调用，output 须与输入及权重分离。
 */
int samn_module_forward(unsigned input_dim,
                        const float *x, const uint8_t *qkv_weight,
                        float qkv_scale, uint8_t qkv_zero_point,
                        const float qkv_bias[SAMN_QKV_OUT],
                        const uint8_t linear_out_weight[SAMN_DIM][SAMN_DIM],
                        float linear_out_scale, uint8_t linear_out_zero_point,
                        const float linear_out_bias[SAMN_DIM],
                        const float fsmn_weight[SAMN_DIM][SAMN_TAPS],
                        unsigned mask_start, float output[SAMN_SEQ][SAMN_DIM]);

/* 当前 L02 目录的 .bin 路径，可直接作为 samn_module 的路径参数。 */
#define SAMN_INPUT_PATH "L02_SANM/S01_Layernorm/output.bin"
#define SAMN_QKV_WEIGHT_PATH "L02_SANM/S02_QKVLinear/weight.bin"
#define SAMN_QKV_BIAS_PATH "L02_SANM/S02_QKVLinear/bias.bin"
#define SAMN_LINEAR_OUT_WEIGHT_PATH "L02_SANM/S03_Atten/linear_out/weight.bin"
#define SAMN_LINEAR_OUT_BIAS_PATH "L02_SANM/S03_Atten/linear_out/bias.bin"
#define SAMN_FSMN_WEIGHT_PATH "L02_SANM/S04_FSMN/weight.bin"
#define SAMN_OUTPUT_PATH "L02_SANM/samn_module_output.bin"

/* 量化标量见 S02_QKVLinear/quant_params.txt：
 * qkv_scale = 0.03084169328212738f，qkv_zero_point = 121。
 * 输出投影的量化标量见 S03_Atten/linear_out/weight_{scale,zero_point}.bin：
 * linear_out_scale = 0.04231211915612221f，linear_out_zero_point = 128。
 * mask_start 为有效序列长度，范围 [1, 128]；成功返回 0，失败返回 1。
 */
int samn_module(const char *input_path,       /* float32 [128,560]，LayerNorm 输出 */
                const char *qkv_weight_path, /* uint8 [1536,560] */
                float qkv_scale,
                uint8_t qkv_zero_point,
                const char *qkv_bias_path,   /* float32 [1536] */
                const char *linear_out_weight_path, /* uint8 [512,512]，out,in */
                float linear_out_scale,
                uint8_t linear_out_zero_point,
                const char *linear_out_bias_path, /* float32 [512] */
                const char *fsmn_weight_path,/* float32 [512,11] */
                unsigned mask_start,
                const char *output_path);   /* float32 [128,512] */

#endif
