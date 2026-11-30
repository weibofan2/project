"""PyTorch Tensor接口；本文件的dtype、shape与cpp/operators中的同名算子一致。
CPU前向算法验证，非训练反向或硬件比特对齐模型。"""
import math
from typing import Optional
import torch
from ..native import invoke, pointer as p
from ._validation import tensor, affine

@torch.library.custom_op('algosim::rope', mutates_args=(), device_types='cpu')
def rope_fp16_BHTD_BTD_to_BHTD(
    input_fp16_BHTD: torch.Tensor,
    cos_fp16_BTD: torch.Tensor,
    sin_fp16_BTD: torch.Tensor,
) -> torch.Tensor:
    """CPU FP16 x[B,H,T,D]，cos/sin[B,T,D] -> 同shape输出。
D为偶数、沿H广播；前后半rotate_half，两个乘积分别FP16舍入。
cos/sin由调用者生成，此核只应用旋转。"""
    input_fp16_BHTD = tensor(input_fp16_BHTD)
    cos_fp16_BTD = tensor(cos_fp16_BTD)
    sin_fp16_BTD = tensor(sin_fp16_BTD)
    if input_fp16_BHTD.ndim != 4 or input_fp16_BHTD.shape[-1] % 2 or cos_fp16_BTD.shape != (input_fp16_BHTD.shape[0], input_fp16_BHTD.shape[2], input_fp16_BHTD.shape[3]) or (sin_fp16_BTD.shape != cos_fp16_BTD.shape):
        raise ValueError('RoPE expects x[B,H,T,D], cos/sin[B,T,D], D even')
    x = input_fp16_BHTD.float()
    cosine = cos_fp16_BTD.float()
    sine = sin_fp16_BTD.float()
    x_cosine = torch.empty_like(x)
    rotated_sine = torch.empty_like(x)
    invoke('as_rope', *x.shape, p(x), p(cosine), p(sine),
           p(x_cosine), p(rotated_sine))
    # 模型需要的两处乘积舍入边界使用PyTorch原生类型转换实现。
    # C++算子内不包含自定义half、pack、load或store转换函数。
    return x_cosine.to(torch.float16) + rotated_sine.to(torch.float16)

@rope_fp16_BHTD_BTD_to_BHTD.register_fake
def _fake_rope_fp16_BHTD_BTD_to_BHTD(input_fp16_BHTD, cos_fp16_BTD, sin_fp16_BTD):
    return torch.empty_like(input_fp16_BHTD)
