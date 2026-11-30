# 共享数值算子

norm.cpp/.h为同门原始文件：FP16[m,dim]激活，FP32 gamma/beta，norm_type=0 LayerNorm、1 RMSNorm。使用支持_Float16的编译器构建；直接调用方提供真正的fp16缓冲，不强转float*。

其他算子多数采用标准float*。L2Norm单独位于l2norm.cpp/.h，不扩展原Norm模式。各头文件明确dtype、shape和布局，不能仅凭同目录就假设所有接口类型相同。

项目只编译一份共享Norm。configs/peer_norm.json记录原件SHA256，docs/peer_norm.md说明Python适配和验证。所有文件仅依赖同名头文件和公共标准库；无模型固定尺寸或私有half转换工具。
