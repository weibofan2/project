"""PyTorch Tensor接口；本文件的dtype、shape与cpp/operators中的同名算子一致。
CPU前向算法验证，非训练反向或硬件比特对齐模型。"""
from typing import Optional, Tuple
import torch
from ..native import invoke, pointer as p
from ._validation import tensor

@torch.library.custom_op('algosim::split_heads', mutates_args=(), device_types='cpu')
def split_heads_fp16_BTC_to_BHTD(input_fp16_BTC: torch.Tensor, H: int) -> torch.Tensor:
    """CPU FP16 [B,T,H*D] -> [B,H,T,D]；实际转置并复制为连续Tensor。"""
    input_fp16_BTC = tensor(input_fp16_BTC)
    if input_fp16_BTC.ndim != 3 or H <= 0 or input_fp16_BTC.shape[-1] % H:
        raise ValueError('Split expects [B,T,H*D]')
    B, T, C = input_fp16_BTC.shape
    D = C // H
    x = input_fp16_BTC.float()
    y = torch.empty((B, H, T, D), dtype=torch.float32)
    invoke('as_split_heads', B, T, H, D, p(x), p(y))
    return y.to(torch.float16)

@split_heads_fp16_BTC_to_BHTD.register_fake
def _fake_split_heads_fp16_BTC_to_BHTD(input_fp16_BTC, H):
    return input_fp16_BTC.new_empty((input_fp16_BTC.shape[0], H, input_fp16_BTC.shape[1], input_fp16_BTC.shape[2] // H))

@torch.library.custom_op('algosim::merge_heads', mutates_args=(), device_types='cpu')
def merge_heads_fp16_BHTD_to_BTC(input_fp16_BHTD: torch.Tensor) -> torch.Tensor:
    """CPU FP16 [B,H,T,D] -> [B,T,H*D]；Split Heads的逆布局。"""
    input_fp16_BHTD = tensor(input_fp16_BHTD)
    if input_fp16_BHTD.ndim != 4:
        raise ValueError('Merge expects [B,H,T,D]')
    B, H, T, D = input_fp16_BHTD.shape
    x = input_fp16_BHTD.float()
    y = torch.empty((B, T, H * D), dtype=torch.float32)
    invoke('as_merge_heads', B, H, T, D, p(x), p(y))
    return y.to(torch.float16)

@merge_heads_fp16_BHTD_to_BTC.register_fake
def _fake_merge_heads_fp16_BHTD_to_BTC(input_fp16_BHTD):
    return input_fp16_BHTD.new_empty((input_fp16_BHTD.shape[0], input_fp16_BHTD.shape[2], input_fp16_BHTD.shape[1] * input_fp16_BHTD.shape[3]))

@torch.library.custom_op('algosim::kv_cache', mutates_args=(), device_types='cpu')
def kv_cache_fp16_BHPD_BHTD_to_BHSD(
    key_fp16_BHTD: torch.Tensor,
    value_fp16_BHTD: torch.Tensor,
    past_key_fp16_BHPD: Optional[torch.Tensor]=None,
    past_value_fp16_BHPD: Optional[torch.Tensor]=None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """CPU FP16新K/V[B,H,T,D]，可选历史K/V[B,H,P,D]。
返回两个新Tensor[B,H,P+T,D]；按序列轴追加，未做硬件缓存布局。"""
    key_fp16_BHTD = tensor(key_fp16_BHTD)
    value_fp16_BHTD = tensor(value_fp16_BHTD)
    if key_fp16_BHTD.ndim != 4 or key_fp16_BHTD.shape != value_fp16_BHTD.shape or (past_key_fp16_BHPD is None) != (past_value_fp16_BHPD is None):
        raise ValueError('K/V cache inputs mismatch')
    B, H, T, D = key_fp16_BHTD.shape
    P = 0
    if past_key_fp16_BHPD is not None:
        past_key_fp16_BHPD = tensor(past_key_fp16_BHPD)
        past_value_fp16_BHPD = tensor(past_value_fp16_BHPD)
        if past_key_fp16_BHPD.ndim != 4 or past_key_fp16_BHPD.shape != past_value_fp16_BHPD.shape or past_key_fp16_BHPD.shape[:2] != (B, H) or (past_key_fp16_BHPD.shape[-1] != D):
            raise ValueError('Historical K/V dimensions mismatch')
        P = past_key_fp16_BHPD.shape[2]
    past_k = None if past_key_fp16_BHPD is None else past_key_fp16_BHPD.float()
    past_v = None if past_value_fp16_BHPD is None else past_value_fp16_BHPD.float()
    k = key_fp16_BHTD.float()
    v = value_fp16_BHTD.float()
    out_k = torch.empty((B, H, P + T, D), dtype=torch.float32)
    out_v = torch.empty_like(out_k)
    invoke('as_kv_cache', B, H, P, T, D, p(past_k), p(past_v), p(k), p(v),
           p(out_k), p(out_v))
    return out_k.to(torch.float16), out_v.to(torch.float16)

@kv_cache_fp16_BHPD_BHTD_to_BHSD.register_fake
def _fake_kv_cache_fp16_BHPD_BHTD_to_BHSD(
    key_fp16_BHTD,
    value_fp16_BHTD,
    past_key_fp16_BHPD=None,
    past_value_fp16_BHPD=None,
):
    S = key_fp16_BHTD.shape[2] + (0 if past_key_fp16_BHPD is None else past_key_fp16_BHPD.shape[2])
    shape = (*key_fp16_BHTD.shape[:2], S, key_fp16_BHTD.shape[3])
    return (key_fp16_BHTD.new_empty(shape), value_fp16_BHTD.new_empty(shape))
