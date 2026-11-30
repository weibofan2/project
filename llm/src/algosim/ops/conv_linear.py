"""统一注册的C++算子：MODE=0表示Conv2d，MODE=1表示Linear；模型数据存储为FP16。

Linear输入x[B,T,C]、权重w[O,C]、偏置b[O]，输出y[B,T,O]，内部FP32累加。
Conv2d输入x[B,C,H,W]、权重w[O,C/G,KH,KW]、偏置b[O]，输出y[B,O,OH,OW]。
模式控制形状和布局语义，实际共用同一C++入口，并非只在Python中分发到两个旧核。"""
from typing import Optional
import torch
from ..native import invoke, pointer as p
from ._validation import tensor, affine
MODE_CONV2D = 0
MODE_LINEAR = 1

def _pair(value, name):
    if isinstance(value, int) and (not isinstance(value, bool)):
        return (value, value)
    if isinstance(value, (tuple, list)) and len(value) == 2 and all((isinstance(v, int) and (not isinstance(v, bool)) for v in value)):
        return (value[0], value[1])
    raise ValueError(f'{name} must be an integer or a pair of integers')

def _dimensions(input_shape, weight_shape, MODE: int, SH, SW, PH, PW, DH, DW, groups):
    if type(MODE) is not int or MODE not in (0, 1):
        raise ValueError('MODE must be 0 (Conv2d) or 1 (Linear); Conv1d is separate')
    if not input_shape or any((n <= 0 for n in input_shape + weight_shape)):
        raise ValueError('Empty tensors are not supported')
    if MODE == 1:
        if len(weight_shape) != 2 or input_shape[-1] != weight_shape[1]:
            raise ValueError('Linear MODE=1 expects input[...,C] and weight[O,C]')
        if (SH, SW, PH, PW, DH, DW, groups) != (1, 1, 0, 0, 1, 1, 1):
            raise ValueError('Linear mode does not accept stride/padding/dilation/groups changes')
        C = weight_shape[1]
        R = 1
        for dimension in input_shape[:-1]:
            R *= dimension
        O = weight_shape[0]
        return ((*input_shape[:-1], O), O, (1, R, C, 1, 1, O, 1, 1, 1, 1, 0, 0, 1, 1, 1))
    if len(input_shape) != 4 or len(weight_shape) != 4:
        raise ValueError('Conv2d mode expects input[B,C,H,W], weight[O,C/G,KH,KW]')
    B, C, H, W = input_shape
    O, CI, KH, KW = weight_shape
    if min(SH, SW, DH, DW, groups) <= 0 or min(PH, PW) < 0:
        raise ValueError('Invalid stride/padding/dilation/groups')
    if C % groups or O % groups or CI != C // groups:
        raise ValueError('Conv2d group/channel dimensions mismatch')
    OH = (H + 2 * PH - DH * (KH - 1) - 1) // SH + 1
    OW = (W + 2 * PW - DW * (KW - 1) - 1) // SW + 1
    if OH <= 0 or OW <= 0:
        raise ValueError('Convolution output is empty')
    return ((B, O, OH, OW), O, (0, B, C, H, W, O, KH, KW, SH, SW, PH, PW, DH, DW, groups))

@torch.library.custom_op('algosim::conv_linear', mutates_args=(), device_types='cpu')
def _conv_linear_fp16_BTC_or_BCHW_to_BTO_or_BOHW(
    input_fp16_BTC_or_BCHW: torch.Tensor,
    weight_fp16_OC_or_OIHW: torch.Tensor,
    bias_fp16_O: Optional[torch.Tensor],
    MODE: int,
    SH: int,
    SW: int,
    PH: int,
    PW: int,
    DH: int,
    DW: int,
    groups: int,
) -> torch.Tensor:
    input_tensor = tensor(input_fp16_BTC_or_BCHW)
    weight_tensor = tensor(weight_fp16_OC_or_OIHW, 'weight')
    output_shape, channels, dimensions = _dimensions(tuple(input_tensor.shape), tuple(weight_tensor.shape), MODE, SH, SW, PH, PW, DH, DW, groups)
    bias_tensor = affine(bias_fp16_O, channels, 'bias')
    # 使用PyTorch公共接口转换类型，C++计算核不自定义FP16表示。
    x = input_tensor.float()
    weight = weight_tensor.float()
    bias = None if bias_tensor is None else bias_tensor.float()
    y = torch.empty(output_shape, dtype=torch.float32)
    mode, *shape = dimensions
    invoke('as_conv_linear', *shape, p(x), p(weight), p(bias), p(y), mode)
    return y.to(torch.float16)

@_conv_linear_fp16_BTC_or_BCHW_to_BTO_or_BOHW.register_fake
def _fake_conv_linear(
    input_fp16_BTC_or_BCHW,
    weight_fp16_OC_or_OIHW,
    bias_fp16_O,
    MODE: int,
    SH,
    SW,
    PH,
    PW,
    DH,
    DW,
    groups,
):
    output_shape, _, _ = _dimensions(tuple(input_fp16_BTC_or_BCHW.shape), tuple(weight_fp16_OC_or_OIHW.shape), MODE, SH, SW, PH, PW, DH, DW, groups)
    return input_fp16_BTC_or_BCHW.new_empty(output_shape)

def conv_linear_fp16_BTC_or_BCHW_to_BTO_or_BOHW(
    input_fp16_BTC_or_BCHW: torch.Tensor,
    weight_fp16_OC_or_OIHW: torch.Tensor,
    bias_fp16_O: Optional[torch.Tensor]=None,
    MODE: int=0,
    stride=1,
    padding=0,
    dilation=1,
    groups: int=1,
) -> torch.Tensor:
    """MODE=0表示Conv2d：[B,C,H,W]与[O,C/G,KH,KW]计算后输出[B,O,OH,OW]。

    MODE=1表示Linear：[B,T,C]与[O,C]计算后输出[B,T,O]；也接受[C]、[T,C]
    或更高维的[...,C]，将前缀维度展平为R行。
    模型输入输出为FP16，内部FP32累加；空间参数接受标量或整数对。
    Linear模式只接受默认的卷积空间参数，其他模式明确拒绝。"""
    # 调度器可能把布尔值转换为整数，因此先在公共接口检查模式类型，
    # 避免将True误当成Linear模式。
    if type(MODE) is not int or MODE not in (MODE_CONV2D, MODE_LINEAR):
        raise ValueError('MODE must be integer 0 (Conv2d) or 1 (Linear)')
    if not isinstance(groups, int) or isinstance(groups, bool):
        raise ValueError('groups must be an integer')
    return _conv_linear_fp16_BTC_or_BCHW_to_BTO_or_BOHW(input_fp16_BTC_or_BCHW, weight_fp16_OC_or_OIHW, bias_fp16_O, MODE, *_pair(stride, 'stride'), *_pair(padding, 'padding'), *_pair(dilation, 'dilation'), groups)

def linear_fp16_BTC_OC_to_BTO(
    input_fp16_BTC: torch.Tensor,
    weight_fp16_OC: torch.Tensor,
    bias_fp16_O: Optional[torch.Tensor]=None,
) -> torch.Tensor:
    """FP16输入[B,T,C]与权重[O,C]计算得到[B,T,O]，仅适配统一算子的MODE=1。

    也支持任意前缀[...,C]，输出保持该前缀并将最后维改为O。"""
    return conv_linear_fp16_BTC_or_BCHW_to_BTO_or_BOHW(input_fp16_BTC, weight_fp16_OC, bias_fp16_O, MODE=1)

def conv2d_fp16_BCHW_OIHW_to_BOHW(
    input_fp16_BCHW: torch.Tensor,
    weight_fp16_OIHW: torch.Tensor,
    bias_fp16_O: Optional[torch.Tensor]=None,
    stride=1,
    padding=0,
    dilation=1,
    groups: int=1,
) -> torch.Tensor:
    """FP16输入采用NCHW、权重采用OIHW，输出为NOHW；适配统一算子的二维卷积模式。"""
    return conv_linear_fp16_BTC_or_BCHW_to_BTO_or_BOHW(input_fp16_BCHW, weight_fp16_OIHW, bias_fp16_O, 0, stride, padding, dilation, groups)
