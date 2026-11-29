#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "decode.h"

/* tokens.txt 每行格式：token id；按显式 id 建立内存索引。 */
int ctc_load_vocabulary(const char *path, CtcVocabulary *vocabulary)
{
    if (!path || !vocabulary)
        return 1;
    FILE *file = fopen(path, "r");
    if (!file) {
        perror(path);
        return 1;
    }

    char token[256];
    unsigned id;
    unsigned count = 0;
    int status;
    while ((status = fscanf(file, "%255s %u", token, &id)) == 2) {
        if (id >= CTC_VOCAB_SIZE || vocabulary->tokens[id] != NULL) {
            fprintf(stderr, "Invalid or duplicate token ID: %u\n", id);
            fclose(file);
            return 1;
        }
        size_t bytes = strlen(token) + 1;
        vocabulary->tokens[id] = malloc(bytes);
        if (!vocabulary->tokens[id]) {
            perror("malloc");
            fclose(file);
            return 1;
        }
        memcpy(vocabulary->tokens[id], token, bytes);
        ++count;
    }
    int read_error = ferror(file);
    int close_error = fclose(file);
    if (status != EOF || read_error || close_error || count != CTC_VOCAB_SIZE) {
        fprintf(stderr, "Invalid vocabulary or read error: %s (loaded %u tokens)\n",
                path, count);
        return 1;
    }
    return 0;
}

void ctc_free_vocabulary(CtcVocabulary *vocabulary)
{
    if (!vocabulary)
        return;
    for (unsigned i = 0; i < CTC_VOCAB_SIZE; ++i) {
        free(vocabulary->tokens[i]);
        vocabulary->tokens[i] = NULL;
    }
}

int ctc_tokens_to_text(const CtcVocabulary *vocabulary, const unsigned *token_ids,
                        unsigned count, char *text, size_t text_capacity)
{
    if (!vocabulary || (!token_ids && count != 0) || !text || !text_capacity)
        return 1;
    size_t used = 0;
    text[0] = '\0';
    for (unsigned i = 0; i < count; ++i) {
        unsigned id = token_ids[i];
        if (id >= CTC_VOCAB_SIZE || !vocabulary->tokens[id]) {
            fprintf(stderr, "Unknown token ID: %u\n", id);
            text[0] = '\0';
            return 1;
        }
        const char *piece = vocabulary->tokens[id];
        size_t length = strlen(piece);
        if (id <= 2 || (length >= 4 && strncmp(piece, "<|", 2) == 0 &&
                        strcmp(piece + length - 2, "|>") == 0))
            continue;
        while (*piece) {
            char value;
            if (strncmp(piece, "\xe2\x96\x81", 3) == 0) {
                piece += 3;
                if (used == 0 || text[used - 1] == ' ')
                    continue;
                value = ' ';
            } else {
                value = *piece++;
            }
            if (used + 1 >= text_capacity) {
                fputs("Text buffer is too small\n", stderr);
                text[0] = '\0';
                return 1;
            }
            text[used++] = value;
            text[used] = '\0';
        }
    }
    while (used && text[used - 1] == ' ')
        --used;
    text[used] = '\0';
    return 0;
}

#ifndef ASR_CTC_NO_MAIN
int main(void)
{
    const char *vocabulary_path = "CTC/tokens.txt";
    static CtcVocabulary vocabulary;
    const unsigned token_ids[] = {
        12227, 19359, 13161, 18926, 13153, 9931, 9991,
        14487, 16535, 9932, 10686, 10019, 14487
    };
    int status = ctc_load_vocabulary(vocabulary_path, &vocabulary);
    if (status != 0)
        goto cleanup;

    char text[4096];
    status = ctc_tokens_to_text(&vocabulary, token_ids,
                                sizeof token_ids / sizeof token_ids[0], text, sizeof text);
    if (status == 0)
        puts(text);

cleanup:
    ctc_free_vocabulary(&vocabulary);
    return status;
}
#endif
