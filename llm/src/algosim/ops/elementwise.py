"""PyTorch Tensor接口；本文件的dtype、shape与cpp/operators中的同名算子一致。
CPU前向算法验证，非训练反向或硬件比特对齐模型。"""
import math
from typing import Optional
import torch
from ..native import invoke, pointer as p
from ._validation import tensor, affine

@torch.library.custom_op('algosim::elementwise', mutates_args=(), device_types='cpu')
def elementwise_fp16_N_to_N(
    input_fp16_N: torch.Tensor,
    other_fp16_N: Optional[torch.Tensor]=None,
    mode: str='silu',
) -> torch.Tensor:
    """CPU FP16任意shape -> 相同shape，不做broadcast。
mode=silu/gelu/relu是一元；add/mul需要other与x同shape。
各模式派发独立C++算子；FP32逐元素计算、FP16输出。"""
    input_fp16_N = tensor(input_fp16_N)
    modes = {'silu': 0, 'gelu': 1, 'relu': 2, 'add': 3, 'mul': 4}
    if mode not in modes:
        raise ValueError('Unknown activation/elementwise mode')
    if mode in ('add', 'mul'):
        if other_fp16_N is None or other_fp16_N.shape != input_fp16_N.shape:
            raise ValueError('Binary modes require equal-shaped tensors')
        other_fp16_N = tensor(other_fp16_N, 'other')
    elif other_fp16_N is not None:
        raise ValueError('Unary modes do not take other tensor')
    x = input_fp16_N.float()
    other = None if other_fp16_N is None else other_fp16_N.float()
    y = torch.empty_like(x)
    invoke('as_elementwise', x.numel(), p(x), p(other), p(y), modes[mode])
    return y.to(torch.float16)

@elementwise_fp16_N_to_N.register_fake
def _fake_elementwise_fp16_N_to_N(input_fp16_N, other_fp16_N=None, mode='silu'):
    return torch.empty_like(input_fp16_N)

def silu_fp16_N_to_N(input_fp16_N: torch.Tensor) -> torch.Tensor:
    """FP16 [N]输入输出，计算x/(1+exp(-x))；保留Python张量的原始形状。"""
    return elementwise_fp16_N_to_N(input_fp16_N, mode='silu')

def gelu_fp16_N_to_N(input_fp16_N: torch.Tensor) -> torch.Tensor:
    """FP16 [N]输入输出，使用GELU的精确erf形式；保留Python张量原始形状。"""
    return elementwise_fp16_N_to_N(input_fp16_N, mode='gelu')

def relu_fp16_N_to_N(input_fp16_N: torch.Tensor) -> torch.Tensor:
    """FP16 [N]输入输出，计算max(x,0)；保留Python张量的原始形状。"""
    return elementwise_fp16_N_to_N(input_fp16_N, mode='relu')

def add_fp16_N_N_to_N(input_fp16_N: torch.Tensor, other_fp16_N: torch.Tensor) -> torch.Tensor:
    """两组FP16 [N]相加并输出FP16 [N]；输入形状必须一致，不做广播。"""
    return elementwise_fp16_N_to_N(input_fp16_N, other_fp16_N, 'add')

def multiply_fp16_N_N_to_N(
    input_fp16_N: torch.Tensor,
    other_fp16_N: torch.Tensor,
) -> torch.Tensor:
    """两组FP16 [N]相乘并输出FP16 [N]；输入形状必须一致，不做广播。"""
    return elementwise_fp16_N_to_N(input_fp16_N, other_fp16_N, 'mul')
