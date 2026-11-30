#ifndef PROJECT_LLM_H
#define PROJECT_LLM_H
#include <stddef.h>

/* UTF-8识别文本 -> 本地Qwen3回答。成功返回0，失败返回1。
 * Python解释器由LLM_PYTHON指定（默认python），配置由LLM_CONFIG指定，
 * 默认读取项目中的llm/config.local.json。调用时以project为工作目录。
 * prompt通过匿名管道stdin传递，不拼接shell命令，不生成中间文本/bin。
 * reply_capacity包括末尾NUL；错误时清空reply。当前是同步单轮调用。
 */
int llm_generate(const char *prompt, char *reply, size_t reply_capacity);
#endif
