#include "llm/llm.h"
#include <assert.h>
#include <stdio.h>

int main(void)
{
    char out[32] = "unchanged";
    assert(llm_generate(NULL, out, sizeof out) != 0 && out[0] == '\0');
    assert(llm_generate("", out, sizeof out) != 0 && out[0] == '\0');
    assert(llm_generate("test", NULL, 0) != 0);
    assert(llm_generate("test", out, 1) != 0 && out[0] == '\0');
    puts("C LLM interface argument checks: PASS");
    return 0;
}
