#ifndef ASR_DEMO_H
#define ASR_DEMO_H

/* 内存中的 float32[frames,560] -> CTC 去重、去 blank 后的 token IDs。
 * frames 范围 [1,124]；capacity 至少为 frames+4。
 * model_dir 是包含 L01～L07 和 CTC 的 asr 目录，可传相对路径。
 * 不生成文件；内部静态缓冲区不支持并发调用。
 */
int asr_infer_features(const float *data, unsigned frames, const char *model_dir,
                        unsigned *token_ids, unsigned capacity, unsigned *token_count);

#endif
