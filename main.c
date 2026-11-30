#include <stdio.h>
#include <string.h>
#include "asr.h"
#include "llm/llm.h"

int main(int argc, char **argv)
{
    const char *wav = "asr/test4.wav";
    int asr_only = 0;
    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "--asr-only")) asr_only = 1;
        else if (!strcmp(argv[i], "--wav") && i + 1 < argc) wav = argv[++i];
        else {
            FILE *stream = !strcmp(argv[i], "--help") ? stdout : stderr;
            fprintf(stream, "Usage: %s [--asr-only] [--wav path.wav]\n", argv[0]);
            return stream == stdout ? 0 : 2;
        }
    }
    char text[4096];
    if (asr_recognize(wav, "asr", text, sizeof text))
        return 1;
    puts(text);
    fflush(stdout);
    if (asr_only) return 0;
    if (!text[0]) {
        fputs("ASR returned empty text; LLM was not called\n", stderr);
        return 1;
    }
    char reply[16384];
    if (llm_generate(text, reply, sizeof reply)) {
        fputs("LLM failed. Check LLM_PYTHON and llm/config.local.json; use --asr-only for ASR.\n", stderr);
        return 1;
    }
    puts(reply);
    return 0;
}
