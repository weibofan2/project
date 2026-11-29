# SenseVoice C 推理

使用现有的 C 算子完成 WAV 音频到文字的识别。预处理、模型推理、CTC 解码之间通过内存传递数据，识别接口不生成中间 `.bin` 文件。

## 目录布局

上传时只需上传整个 `project` 文件夹，`asr` 已包含在其中：

```text
project/
├── main.c                 # 调用 asr_recognize
├── Makefile
├── README.md
└── asr/
    ├── asr.c / asr.h       # 完整识别函数
    ├── process.c          # WAV -> Fbank -> LFR + CMVN
    ├── demo.c             # 内存特征 -> L01～L07 -> token IDs
    ├── CTC/               # 词表加载和 token -> 文字
    ├── L01_InputPrepare/
    ├── L02_SANM/
    ├── L03_SANM49/ ... L07_CTCLinear/
    └── test4.wav
```

## 编译运行

需要 C11 编译器、Make、ar 和数学库。

```sh
cd project
make
./main
```

也可以在 `project` 的上级目录执行 `make -C project run`。`main.c` 中默认读取 `asr/test4.wav`，模型根目录是 `asr`，因此直接执行程序时应以 `project` 为当前工作目录。整个 `project` 可以移动到其他位置，不依赖用户名、固定磁盘路径或外部的同级 `asr` 目录。

## 识别接口

```c
#include "asr.h"

char text[4096];
int status = asr_recognize("asr/test4.wav", "asr", text, sizeof text);
```

返回 `0` 表示成功，`text` 是 UTF-8 文本；返回 `1` 表示失败，详情写到标准错误。词表先读入内存；随后预处理得到的 `res.data` 直接送入模型。解码按 CTC 顺序合并连续重复 token、去掉 blank `0`，过滤语言和任务标签，并将 SentencePiece 的 `▁` 转为空格。

输入要求是 16 kHz、单声道、16-bit PCM WAV，至少 25 ms。当前算子固定使用 `M=128`，其中有 4 个任务位置，因此 LFR 后最多接受 124 帧。过长音频会报错，不会静默截断。底层包含静态缓冲区，不能并发调用。

## 独立入口和权重

在 `asr` 目录中运行 `make demo` 后，`./demo` 仍可读取已有的 `fbank.bin` 并打印处理后的 token IDs。`make process` / `./process` 只在内存中生成特征并打印尺寸。`make CTC/decode` / `./CTC/decode` 可检查词表映射。各层独立的 `test.c` 使用相对于各自测试目录的路径，应进入对应目录运行。

模型运行仍需读取权重 `.bin`；不要删除或忽略 `weight.bin`、`bias.bin`、gamma/beta、量化参数等模型数据。`.gitignore` 只排除编译产物和已知的中间输出。manifest 和量化说明中指向 `../sensevoice/analysis/` 的路径仅记录原始导出来源，运行 C 程序不依赖该 ONNX 文件，上传 `project` 无需附带该外部目录。
