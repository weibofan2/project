#include <stdio.h>
#include "asr.h"

int main(void)
{
    char text[4096];
    if (asr_recognize("asr/test4.wav", "asr", text, sizeof text))
        return 1;
    puts(text);
    //llm推理
    return 0;
}
