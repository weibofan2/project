#ifndef SANM_LAYER_H
#define SANM_LAYER_H

enum { SANM_LAYER_SEQ = 128, SANM_LAYER_DIM = 512 };

/* 内存输入接口，用于连续执行多层；输入输出缓冲区须分离。 */
int sanm_layer_forward(float x[SANM_LAYER_SEQ][SANM_LAYER_DIM],
                       const char *weights_dir, unsigned mask_start,
                       float output[SANM_LAYER_SEQ][SANM_LAYER_DIM]);

/* input_path 为无文件头的 float32[128,512] 输入文件。
 * output 为调用方提供的 [128,512] 内存缓冲区，不写入输出文件。
 * weights_dir 指向一层权重目录，如 L03_SANM49/01。
 * mask_start 为有效序列长度，范围 [1,128]。
 * 成功返回 0，失败返回 1；内部静态缓冲区不支持并发调用。
 */
int sanm_layer(const char *input_path, const char *weights_dir,
               unsigned mask_start, float output[SANM_LAYER_SEQ][SANM_LAYER_DIM]);

#endif
