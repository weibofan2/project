#ifndef ASR_RECOGNIZE_H
#define ASR_RECOGNIZE_H

#include <stddef.h>

/* WAV -> 内存特征 -> L01～L07 -> CTC token IDs -> UTF-8 文本。
 * wav_path、model_dir 可使用相对路径；model_dir 指向 asr 目录。
 * text 由调用方提供，text_capacity 包含末尾 '\0'。
 * 不写入任何中间文件；成功返回 0，失败返回 1。
 * 当前输入限制：16 kHz 单声道 16-bit PCM，LFR 后不超过 124 帧。
 * 底层算子包含静态缓冲区，不支持并发调用。
 */
int asr_recognize(const char *wav_path, const char *model_dir,
                   char *text, size_t text_capacity);

#endif
