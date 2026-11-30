"""实际调用同门提供的norm.cpp/.h，输入输出FP16，gamma/beta为FP32。

公共共享接口只支持LayerNorm/RMSNorm。L2Norm单独调用自己的FP32核。
模型中间舍入策略由Python适配完成，不修改同门的C++公式或模式含义。
"""
from typing import Optional
import math
import torch
from ..native import invoke, pointer as p
from ._validation import tensor, parameter

NORM_LAYER=0
NORM_RMS=1
NORM_L2=2  # 仅为Python选择器保留，不传入共享norm。


def _validate_mode_epsilon(norm_type,epsilon):
    if type(norm_type) is not int or norm_type not in (NORM_LAYER,NORM_RMS):
        raise ValueError('共享norm只支持0=LayerNorm、1=RMSNorm')
    # C++ epsilon是float；Python的正有限double可能转成float后为0或Inf。
    scalar=torch.tensor(epsilon,dtype=torch.float32)
    if not math.isfinite(epsilon) or not bool(torch.isfinite(scalar)) or float(scalar)<=0:
        raise ValueError('epsilon必须可表示为正有限FP32')


@torch.library.custom_op('algosim::norm_fp16',mutates_args=(),device_types='cpu')
def norm_fp16_RD_to_RD(
    input_fp16_RD: torch.Tensor,
    gamma_fp32_D: Optional[torch.Tensor]=None,
    beta_fp32_D: Optional[torch.Tensor]=None,
    epsilon: float=1e-6,
    norm_type: int=0,
) -> torch.Tensor:
    """同门共享核：FP16 [...,D] -> FP16 [...,D]；0=Layer、1=RMS。

    gamma/beta可输入FP16或FP32，使用PyTorch统一为FP32。缺省gamma填1，
    Layer缺省beta填0；RMS按同门约定忽略beta。C++真实执行FP32归约和计算。
    """
    x=tensor(input_fp16_RD)
    if x.ndim<1:raise ValueError('输入必须为非空[...,D]')
    _validate_mode_epsilon(norm_type,epsilon)
    D=x.shape[-1];R=x.numel()//D
    if R>0xffffffff//D:raise ValueError('输入超出同门unsigned偏移的安全范围')
    gamma=parameter(gamma_fp32_D,D,'gamma')
    beta=parameter(beta_fp32_D,D,'beta')
    if gamma is None:gamma=torch.ones(D,dtype=torch.float32)
    if norm_type==NORM_LAYER and beta is None:beta=torch.zeros(D,dtype=torch.float32)
    y=torch.empty_like(x)
    invoke('as_norm',R,D,epsilon,p(x),p(gamma),p(beta),p(y),norm_type)
    # 同门公式为E[x²]-E[x]²，特殊大偏置/近常量输入可能出现方差相消。
    # 不暗中改写共享核；明确报告异常，交由数值策略讨论或上层处理。
    if not bool(torch.isfinite(y).all()):
        raise FloatingPointError('共享norm产生非有限结果；请检查FP16溢出或LayerNorm方差相消')
    return y


@norm_fp16_RD_to_RD.register_fake
def _fake_norm_fp16(input_fp16_RD,gamma_fp32_D=None,beta_fp32_D=None,
                    epsilon=1e-6,norm_type=0):
    return torch.empty_like(input_fp16_RD)


@torch.library.custom_op('algosim::l2norm_fp32',mutates_args=(),device_types='cpu')
def l2norm_fp32_RD_to_RD(
    input_fp32_RD: torch.Tensor,
    gamma_fp32_D: Optional[torch.Tensor]=None,
    beta_fp32_D: Optional[torch.Tensor]=None,
    epsilon: float=1e-6,
) -> torch.Tensor:
    """独立L2Norm：FP32 [...,D]，不占用或扩展同门norm_type。"""
    if input_fp32_RD.device.type!='cpu' or input_fp32_RD.dtype!=torch.float32:
        raise TypeError('L2Norm需要CPU FP32输入')
    if input_fp32_RD.ndim<1 or input_fp32_RD.numel()==0 or input_fp32_RD.requires_grad:
        raise ValueError('输入必须为非空推理Tensor[...,D]')
    if not bool(torch.isfinite(input_fp32_RD).all()):raise ValueError('输入必须有限')
    _validate_mode_epsilon(0,epsilon)
    x=input_fp32_RD.contiguous();D=x.shape[-1]
    gamma=parameter(gamma_fp32_D,D,'gamma');beta=parameter(beta_fp32_D,D,'beta')
    y=torch.empty_like(x)
    invoke('as_l2norm',x.numel()//D,D,epsilon,p(x),p(gamma),p(beta),p(y))
    return y


@l2norm_fp32_RD_to_RD.register_fake
def _fake_l2norm_fp32(input_fp32_RD,gamma_fp32_D=None,beta_fp32_D=None,epsilon=1e-6):
    return torch.empty_like(input_fp32_RD)


@torch.library.custom_op('algosim::normalization',mutates_args=(),device_types='cpu')
def normalization_fp16_RD_to_RD(
    input_fp16_RD: torch.Tensor,
    gamma_fp32_D: Optional[torch.Tensor]=None,
    beta_fp32_D: Optional[torch.Tensor]=None,
    mode: str='rms',
    eps: float=1e-6,
    round_before_affine: bool=False,
) -> torch.Tensor:
    """FP16模型适配：共享norm负责Layer/RMS，L2使用独立算子。

    round_before_affine=True：共享norm以gamma=1/beta=0归一化并写FP16，
    随后Python用FP32 gamma/beta执行affine并写FP16；保留Qwen精度边界。
    普通RMS共享接口不使用beta；模型适配器若显式提供beta则在Python中相加。
    """
    x=tensor(input_fp16_RD)
    if x.ndim<1:raise ValueError('输入必须为[...,D]')
    if mode not in ('layer','rms','l2'):raise ValueError('mode需要layer/rms/l2')
    D=x.shape[-1];gamma=parameter(gamma_fp32_D,D,'gamma');beta=parameter(beta_fp32_D,D,'beta')
    if mode=='l2':
        normalized=l2norm_fp32_RD_to_RD(x.float(),epsilon=eps)
        if round_before_affine:normalized=normalized.half().float()
        if gamma is not None:normalized=normalized*gamma
        if beta is not None:normalized=normalized+beta
        return normalized.half()
    norm_type=NORM_LAYER if mode=='layer' else NORM_RMS
    if round_before_affine:
        y=norm_fp16_RD_to_RD(x,epsilon=eps,norm_type=norm_type).float()
        if gamma is not None:y=y*gamma
        if beta is not None:y=y+beta
        return y.half()
    if mode=='rms' and beta is not None:
        # 同门RMSNorm未定义beta；保持既有扩展接口的affine语义在Python中执行。
        # 开启此扩展时不能把beta直接交给共享C++核。
        raise ValueError('同门RMS共享接口不使用beta；需要beta时显式选择round_before_affine=True')
    return norm_fp16_RD_to_RD(x,gamma,beta,eps,norm_type)


@normalization_fp16_RD_to_RD.register_fake
def _fake_normalization(input_fp16_RD,gamma_fp32_D=None,beta_fp32_D=None,
                        mode='rms',eps=1e-6,round_before_affine=False):
    return torch.empty_like(input_fp16_RD)


def rmsnorm_fp16_RD_to_RD(input_fp16_RD: torch.Tensor,
                         gamma_fp32_D: Optional[torch.Tensor]=None,
                         beta_fp32_D: Optional[torch.Tensor]=None,
                         eps: float=1e-6,round_before_affine: bool=False) -> torch.Tensor:
    """FP16 [...,D] RMSNorm；C++实际调用同门norm_type=1。"""
    return normalization_fp16_RD_to_RD(input_fp16_RD,gamma_fp32_D,beta_fp32_D,'rms',eps,round_before_affine)


def layernorm_fp16_RD_to_RD(input_fp16_RD: torch.Tensor,
                           gamma_fp32_D: Optional[torch.Tensor]=None,
                           beta_fp32_D: Optional[torch.Tensor]=None,
                           eps: float=1e-6) -> torch.Tensor:
    """FP16 [...,D] LayerNorm；C++实际调用同门norm_type=0。"""
    return normalization_fp16_RD_to_RD(input_fp16_RD,gamma_fp32_D,beta_fp32_D,'layer',eps,False)


def l2norm_fp16_RD_to_RD(input_fp16_RD: torch.Tensor,
                        gamma_fp32_D: Optional[torch.Tensor]=None,
                        beta_fp32_D: Optional[torch.Tensor]=None,
                        eps: float=1e-6) -> torch.Tensor:
    """FP16 [...,D] L2Norm；与同门Layer/RMS共享核分开。"""
    return normalization_fp16_RD_to_RD(input_fp16_RD,gamma_fp32_D,beta_fp32_D,'l2',eps,False)
