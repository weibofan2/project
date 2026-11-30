"""PyTorch Tensor接口；本文件的dtype、shape与cpp/operators中的同名算子一致。
CPU前向算法验证，非训练反向或硬件比特对齐模型。"""
import math
import torch
from ..native import invoke, pointer as p
from ._validation import tensor
from .softmax import softmax_fp16_RS_to_RS

@torch.library.custom_op('algosim::qk_matmul', mutates_args=(), device_types='cpu')
def qk_matmul_fp16_BHTD_BHSD_to_BHTS(
    query_fp16_BHTD: torch.Tensor,
    key_fp16_BHSD: torch.Tensor,
) -> torch.Tensor:
    """CPU FP16 Q[B,HQ,T,D]、K[B,HK,S,D] -> scores[B,HQ,T,S]。
HQ可被HK整除；按h//(HQ/HK)选KV头。仅点积，不做缩放或mask。"""
    query_fp16_BHTD = tensor(query_fp16_BHTD)
    key_fp16_BHSD = tensor(key_fp16_BHSD)
    if query_fp16_BHTD.ndim != 4 or key_fp16_BHSD.ndim != 4:
        raise ValueError('Q/K must have rank 4')
    B, HQ, T, D = query_fp16_BHTD.shape
    BK, HK, S, DK = key_fp16_BHSD.shape
    if B != BK or D != DK or HQ % HK:
        raise ValueError('Q/K GQA dimensions mismatch')
    q = query_fp16_BHTD.float()
    k = key_fp16_BHSD.float()
    y = torch.empty((B, HQ, T, S), dtype=torch.float32)
    invoke('as_qk', B, HQ, HK, T, S, D, p(q), p(k), p(y))
    return y.to(torch.float16)

@qk_matmul_fp16_BHTD_BHSD_to_BHTS.register_fake
def _fake_qk_matmul_fp16_BHTD_BHSD_to_BHTS(query_fp16_BHTD, key_fp16_BHSD):
    return query_fp16_BHTD.new_empty((query_fp16_BHTD.shape[0], query_fp16_BHTD.shape[1], query_fp16_BHTD.shape[2], key_fp16_BHSD.shape[2]))

@torch.library.custom_op('algosim::scale_mask', mutates_args=(), device_types='cpu')
def scale_mask_fp16_BHTS_to_BHTS(
    scores_fp16_BHTS: torch.Tensor,
    scale: float,
    past: int=-1,
) -> torch.Tensor:
    """CPU FP16 scores[B,H,T,S] -> 同shape；scale为有限FP32标量。
past=-1无因果mask，否则S=past+T。被屏蔽值存为FP16 -Inf。"""
    scores_fp16_BHTS = tensor(scores_fp16_BHTS)
    if scores_fp16_BHTS.ndim != 4:
        raise ValueError('Scores must be [B,H,T,S]')
    B, H, T, S = scores_fp16_BHTS.shape
    if not math.isfinite(scale) or (past != -1 and (past < 0 or S != past + T)):
        raise ValueError('Invalid scale or causal offset')
    x = scores_fp16_BHTS.float()
    y = torch.empty_like(x)
    invoke('as_scale_mask', B, H, T, S, scale, past, p(x), p(y))
    return y.to(torch.float16)

@scale_mask_fp16_BHTS_to_BHTS.register_fake
def _fake_scale_mask_fp16_BHTS_to_BHTS(scores_fp16_BHTS, scale, past=-1):
    return torch.empty_like(scores_fp16_BHTS)

@torch.library.custom_op('algosim::attention_v', mutates_args=(), device_types='cpu')
def attention_v_fp16_BHTS_BHSD_to_BHTD(
    prob_fp16_BHTS: torch.Tensor,
    value_fp16_BHSD: torch.Tensor,
) -> torch.Tensor:
    """CPU FP16 probabilities[B,HQ,T,S]、V[B,HK,S,D] -> [B,HQ,T,D]。
内部高精度点积；Softmax由独立算子完成。"""
    prob_fp16_BHTS = tensor(prob_fp16_BHTS)
    value_fp16_BHSD = tensor(value_fp16_BHSD)
    if prob_fp16_BHTS.ndim != 4 or value_fp16_BHSD.ndim != 4:
        raise ValueError('P/V must have rank 4')
    B, HQ, T, S = prob_fp16_BHTS.shape
    BV, HK, SV, D = value_fp16_BHSD.shape
    if B != BV or S != SV or HQ % HK:
        raise ValueError('P/V GQA dimensions mismatch')
    probability = prob_fp16_BHTS.float()
    value = value_fp16_BHSD.float()
    y = torch.empty((B, HQ, T, D), dtype=torch.float32)
    invoke('as_attention_v', B, HQ, HK, T, S, D, p(probability), p(value), p(y))
    return y.to(torch.float16)

@attention_v_fp16_BHTS_BHSD_to_BHTD.register_fake
def _fake_attention_v_fp16_BHTS_BHSD_to_BHTD(prob_fp16_BHTS, value_fp16_BHSD):
    return value_fp16_BHSD.new_empty((*prob_fp16_BHTS.shape[:-1], value_fp16_BHSD.shape[-1]))

def attention_fp16_BHTD_BHSD_to_BHTD(
    query_fp16_BHTD,
    key_fp16_BHSD,
    value_fp16_BHSD,
    scale,
    past=-1,
):
    """Python组合入口：QK -> Scale/Mask -> Softmax -> AttentionV。
每步调用独立C++算子，保留完整中间Tensor；未做融合。"""
    if key_fp16_BHSD.shape != value_fp16_BHSD.shape:
        raise ValueError('K/V shapes must match')
    scores = qk_matmul_fp16_BHTD_BHSD_to_BHTS(query_fp16_BHTD, key_fp16_BHSD)
    masked = scale_mask_fp16_BHTS_to_BHTS(scores, scale, past)
    probabilities = softmax_fp16_RS_to_RS(masked)
    return attention_v_fp16_BHTS_BHSD_to_BHTD(probabilities, value_fp16_BHSD)
