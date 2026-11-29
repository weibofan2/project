#include <stdio.h>
#include <stdlib.h>
#include "asr.h"
#include "process.h"
#include "demo.h"
#include "CTC/decode.h"
#include "L01_InputPrepare/kernel.h"

int asr_recognize(const char *wav_path, const char *model_dir,
                   char *text, size_t text_capacity)
{
    if (!wav_path || !model_dir || !text || !text_capacity)
        return 1;
    text[0] = '\0';
    char vocabulary_path[1024];
    int length = snprintf(vocabulary_path, sizeof vocabulary_path,
                           "%s/CTC/tokens.txt", model_dir);
    if (length < 0 || (size_t)length >= sizeof vocabulary_path) {
        fputs("Vocabulary path is too long\n", stderr);
        return 1;
    }
    CtcVocabulary *vocabulary = calloc(1, sizeof *vocabulary);
    if (!vocabulary) {
        perror("calloc");
        return 1;
    }
    Fbank res = {0};
    unsigned token_ids[K1_SEQ], token_count;
    int status = 1;
    if (ctc_load_vocabulary(vocabulary_path, vocabulary) || preprocess_wav(wav_path, &res))
        goto cleanup;
    if (res.cols != K1_DIM || res.rows < 1 || res.rows > K1_FRAMES) {
        fprintf(stderr, "Expected features [T,%d], T in [1,%d]; got [%d,%d]\n",
                K1_DIM, K1_FRAMES, res.rows, res.cols);
        goto cleanup;
    }

    /* 直接传递 process.c 生成的 res.data，整个推理过程中不写 .bin。 */
    if (asr_infer_features(res.data, (unsigned)res.rows, model_dir,
                            token_ids, K1_SEQ, &token_count))
        goto cleanup;
    status = ctc_tokens_to_text(vocabulary, token_ids, token_count, text, text_capacity);

cleanup:
    free_fbank(&res);
    ctc_free_vocabulary(vocabulary);
    free(vocabulary);
    if (status != 0)
        text[0] = '\0';
    return status;
}
