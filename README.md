# SenseVoice C 语音识别项目

上传整个 `project` 文件夹即可，源码、模型权重、词表和示例音频均包含在 `asr/` 内。

```text
project/
├── main.c
├── Makefile
├── README.md
└── asr/                 # 识别实现、模型权重、CTC 词表及 test4.wav
```

需要 C11 编译器、Make、ar 和数学库。在 `project` 目录编译运行：

```sh
make
./main
```

从上级目录运行时使用 `make -C project run`，该目标会切换到正确的运行目录。编译过程会自动进入 `asr` 构建静态库 `libasr.a`。

`main.c` 调用 `asr_recognize("asr/test4.wav", "asr", ...)`，从 WAV 直接得到 UTF-8 文字，全程不生成中间 `.bin`。切换输入音频时修改这一个调用中的 WAV 路径；直接执行 `./main` 时，以 `project` 为当前工作目录。

接口和输入限制见 [asr/README.md](asr/README.md)。保留 `asr` 中的模型权重 `.bin` 和 `CTC/tokens.txt`，整个 `project` 可移动到其他位置后重新编译运行。
