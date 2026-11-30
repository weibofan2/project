# 本地语音链：SenseVoice ASR → Qwen3 LLM

ASR源码、模型权重、词表和示例音频位于`asr/`；新增LLM源码位于`llm/`。LLM权重通过本机配置加载，不上传Git。

```text
project/
├── main.c
├── Makefile
├── README.md
├── asr/                 # 识别实现、模型权重、CTC 词表及 test4.wav
├── llm/                 # 本地LLM、Tokenizer适配和自写C++算子
└── tests/               # C接口与Python数值/缓存测试
```

需要 C11 编译器、Make、ar 和数学库。在 `project` 目录编译运行：

```sh
make
./main
```

从上级目录运行时使用 `make -C project run`，该目标会切换到正确的运行目录。编译过程会自动进入 `asr` 构建静态库 `libasr.a`。

`main.c`先调用`asr_recognize()`得到UTF-8文本，再调用`llm_generate()`生成本地回答。首次运行前按[LLM说明](llm/README.md)准备Python环境、官方Tokenizer、离线FP16模型和llm/config.local.json，并设置LLM_PYTHON。直接运行时以project为当前工作目录。

```sh
make run-asr                  # 保留单独ASR，等同./main --asr-only
make run ARGS="--wav asr/test4.wav"
make test PYTHON=/path/to/python
```

Windows使用MSYS2的gcc/ar/sh和mingw32-make，主程序名为main.exe。C接口使用内存管道传文本，不拼接shell命令，不生成中间激活文件。原ASR源码未修改。

`.gitattributes`将.bin/.wav声明为binary，防止Windows core.autocrlf将模型中的0A字节改成0D0A。参数和音频内容保持仓库原始Git对象，不重新量化。

本次真实验证：`make run`对test4.wav识别为“开放时间早上九点至下午五点”，LLM回答“早上九点至下午五点。”，8个生成token后遇到结束标记。输出对应当前本地资产、非思考模板和greedy配置，不承诺其他输入或版本输出相同。

接口和输入限制见 [asr/README.md](asr/README.md)。保留 `asr` 中的模型权重 `.bin` 和 `CTC/tokens.txt`，整个 `project` 可移动到其他位置后重新编译运行。
