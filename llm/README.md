# 本地Qwen3 LLM模块

根目录main.c在ASR后调用`llm_generate()`。C接口使用匿名管道启动Python：stdin传UTF-8识别文本，stdout返回回答，stderr显示日志。不拼接shell命令，不生成中间激活BIN或临时文本。

Qwen3-0.6B使用官方GPTQ v1资产离线反量化出的FP16权重。Python只编排Tensor、Tokenizer与类型转换，数值计算调用自写C++算子。没有云端推理，也没有调用Transformers模型forward/generate。

## 文件

```text
llm.c / llm.h         main.c调用的同步C接口
python_entry.py      stdin -> 本地模型 -> stdout
runtime.py           配置、Tokenizer适配、权重常驻、prefill/KV decode
src/algosim/         PyTorch注册、离线量化资产导入
cpp/operators/       公共C++算子，含同门原始norm.cpp/.h
cpp/bindings/        C ABI连接层
prepare_model.py     从本地官方checkpoint导出FP16权重和Tokenizer资产
config.example.json 可提交的配置示例
config.local.json   各人本机配置，Git忽略
```

## 环境和资产

需要Python 3.11+、PyTorch CPU及requirements.txt依赖：

```sh
python -m venv .venv
# Linux/macOS: . .venv/bin/activate
# Windows PowerShell: .venv/Scripts/Activate.ps1
python -m pip install -r llm/requirements.txt
```

数值库需要支持`_Float16`的GCC（或兼容Clang）和OpenMP，MSVC不能直接编译原始共享Norm。Windows可使用MSYS2 UCRT64的g++，Linux使用系统g++。必要时设置`ALGOSIM_CXX`为编译器路径。首次调用自动构建llm/build，后续复用；Norm源码hash记录于norm_source.json，合库不要链接两份同名norm。

模型与Tokenizer不提交Git。若已有完整的FP16模型目录（manifest.json、config.json、fp16/），直接在本机配置中指定它，不能只指向原始GPTQ checkpoint。

若尚未导出，先取得官方`Qwen/Qwen3-0.6B-GPTQ-Int8`本地文件，至少包含model.safetensors、config.json、tokenizer.json、tokenizer_config.json，再执行：

```sh
python llm/prepare_model.py --checkpoint /path/to/model.safetensors
```

默认导出全部28层、原始TXT及FP16 BIN，约1.2GB FP16和3.4GB TXT，保持`Lxx_syy_Operator_role`命名。LM Head共享Embedding，不重复写大权重。`--no-txt`可显式跳过可读原始TXT，仅用于部署资产。脚本不下载、不执行模型远程代码、不重新训练或量化。

复制`config.example.json`为`config.local.json`，填写：

- model_dir：离线FP16模型目录。
- tokenizer_dir：官方本地Tokenizer资产目录。
- max_new_tokens：回答上限，达到上限会停止，可能未结束完整句子。
- max_context：输入加回答的总容量；默认512，不默认分配模型最大上下文。
- threads：PyTorch/C++线程数量。
- system_prompt：单轮语音助手的角色文字。

相对路径相对配置文件所在目录解析。设置`LLM_CONFIG`可选择其他JSON；默认llm/config.local.json。本机路径和权重不放入可提交配置。

## 运行

从项目根目录执行：

```sh
# Linux/macOS
export LLM_PYTHON="$PWD/.venv/bin/python"
make run
```

```powershell
# Windows，先把MSYS2编译器、ar和sh放入PATH
$env:LLM_PYTHON = "$PWD/.venv/Scripts/python.exe"
mingw32-make CC=gcc AR=ar SHELL=sh run
```

LLM_PYTHON只填写解释器路径，不附加其他命令。缺配置、权重、Tokenizer或编译器时返回明确错误，main保留ASR文字，不伪造回答。只运行ASR用`make run-asr`或`./main --asr-only`。

Tokenizer封装读取官方本地词表、BPE和chat_template，使用`enable_thinking=False`；不训练新词表、不重新编号。这是官方Tokenizer兼容适配，尚非完全自研BPE实现。

本模块为同步单轮进程，每次调用加载模型；一次回答期间权重在内存复用，prefill后保留8头KV缓存逐token decode。按EOS或max_new_tokens停止，greedy选择可重复；stderr报告是否EOS。没有常驻服务、多轮对话或TTS，也未做流式播放。

## 测试与数值范围

```sh
make test PYTHON="$LLM_PYTHON"
```

测试覆盖C参数错误处理、Python配置边界、独立PyTorch小模型公式、prefill/逐token/分块decode与完整上下文一致性、EOS/长度上限、缓存重置、Embedding与LMHead权重共享。

共享Norm使用同门原始FP16激活/FP32归约公式，数值误差和大偏置方差相消限制保留。算法仿真器的原始权重和golden不因本次集成被覆盖；端到端能回答不意味着与参考逐位相同。
