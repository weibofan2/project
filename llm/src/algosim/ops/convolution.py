"""独立Conv1d算子：FP16输入[B,C,L]、权重[O,C/G,K]，输出[B,O,OL]。
Linear与Conv2d共用conv_linear.py中的模式控制算子。"""
from typing import Optional
import torch
from ..native import invoke, pointer as p
from ._validation import tensor, affine

@torch.library.custom_op('algosim::conv1d', mutates_args=(), device_types='cpu')
def conv1d_fp16_BCT_OIK_to_BOT(
    input_fp16_BCT: torch.Tensor,
    weight_fp16_OIK: torch.Tensor,
    bias_fp16_O: Optional[torch.Tensor]=None,
    stride: int=1,
    padding: int=0,
    dilation: int=1,
    groups: int=1,
) -> torch.Tensor:
    """CPU FP16：x[B,C,L]、weight[O,C/groups,K]、可选bias[O]。
输出[B,O,OL]，OL=(L+2*padding-dilation*(K-1)-1)//stride+1。"""
    input_fp16_BCT = tensor(input_fp16_BCT)
    weight_fp16_OIK = tensor(weight_fp16_OIK, 'weight')
    if input_fp16_BCT.ndim != 3 or weight_fp16_OIK.ndim != 3:
        raise ValueError('Conv1d expects NCL and OIK')
    B, C, L = input_fp16_BCT.shape
    O, CI, K = weight_fp16_OIK.shape
    if min(stride, dilation, groups) <= 0 or padding < 0 or C % groups or O % groups or (CI != C // groups):
        raise ValueError('Invalid Conv1d parameters')
    OL = (L + 2 * padding - dilation * (K - 1) - 1) // stride + 1
    if OL <= 0:
        raise ValueError('Empty Conv1d output')
    bias_fp16_O = affine(bias_fp16_O, O, 'bias')
    x = input_fp16_BCT.float()
    weight = weight_fp16_OIK.float()
    bias = None if bias_fp16_O is None else bias_fp16_O.float()
    y = torch.empty((B, O, OL), dtype=torch.float32)
    invoke('as_conv1d', B, C, L, O, K, stride, padding, dilation, groups,
           p(x), p(weight), p(bias), p(y))
    return y.to(torch.float16)

@conv1d_fp16_BCT_OIK_to_BOT.register_fake
def _fake_conv1d_fp16_BCT_OIK_to_BOT(
    input_fp16_BCT,
    weight_fp16_OIK,
    bias_fp16_O=None,
    stride=1,
    padding=0,
    dilation=1,
    groups=1,
):
    return input_fp16_BCT.new_empty((input_fp16_BCT.shape[0], weight_fp16_OIK.shape[0], (input_fp16_BCT.shape[2] + 2 * padding - dilation * (weight_fp16_OIK.shape[2] - 1) - 1) // stride + 1))
