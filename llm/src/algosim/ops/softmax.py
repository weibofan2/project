"""PyTorch Tensor接口；本文件的dtype、shape与cpp/operators中的同名算子一致。
CPU前向算法验证，非训练反向或硬件比特对齐模型。"""
import math
from typing import Optional
import torch
from ..native import invoke, pointer as p
from ._validation import tensor, affine

@torch.library.custom_op('algosim::softmax', mutates_args=(), device_types='cpu')
def softmax_fp16_RS_to_RS(input_fp16_RS: torch.Tensor) -> torch.Tensor:
    """CPU FP16 [..., S] -> 同shape概率，沿最后维S。
支持-Inf屏蔽；拒绝NaN/+Inf；全屏蔽行约定输出全0。
内部FP32 exp、FP64求和，最终FP16；有效行和约1。"""
    input_fp16_RS = tensor(input_fp16_RS, finite=False)
    if bool(torch.isnan(input_fp16_RS).any()) or bool(torch.isposinf(input_fp16_RS).any()):
        raise ValueError('Softmax accepts finite inputs or -Inf masks')
    x = input_fp16_RS.float()
    y = torch.empty_like(x)
    invoke('as_softmax', x.numel() // x.shape[-1], x.shape[-1], p(x), p(y))
    return y.to(torch.float16)

@softmax_fp16_RS_to_RS.register_fake
def _fake_softmax_fp16_RS_to_RS(input_fp16_RS):
    return torch.empty_like(input_fp16_RS)
