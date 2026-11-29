#ifndef ASR_CTC_DECODE_H
#define ASR_CTC_DECODE_H

#include <stddef.h>

enum { CTC_VOCAB_SIZE = 25055 };

typedef struct {
    char *tokens[CTC_VOCAB_SIZE];
} CtcVocabulary;

/* vocabulary 须零初始化；成功或失败后均可调用 ctc_free_vocabulary。 */
int ctc_load_vocabulary(const char *path, CtcVocabulary *vocabulary);
void ctc_free_vocabulary(CtcVocabulary *vocabulary);

/* 输入已完成 CTC 去重、去 blank。过滤任务标签，将 SentencePiece ▁ 转为空格。
 * text_capacity 包含结尾的 '\0'；成功返回 0，失败返回 1。
 */
int ctc_tokens_to_text(const CtcVocabulary *vocabulary, const unsigned *token_ids,
                        unsigned count, char *text, size_t text_capacity);

#endif
