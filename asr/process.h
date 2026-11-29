#ifndef ASR_PROCESS_H
#define ASR_PROCESS_H

typedef struct {
    int rows;
    int cols;
    float *data;
} Fbank;

/* 16 kHz、单声道、16-bit PCM WAV -> 内存中的 LFR + CMVN 特征。
 * 成功返回 0；调用方用 free_fbank 释放 res，不生成文件。
 * 预处理使用内部静态状态，不支持并发调用。
 */
int preprocess_wav(const char *path, Fbank *res);
void free_fbank(Fbank *fbank);

#endif
