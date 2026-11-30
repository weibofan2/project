"""PyTorch Tensor接口；本文件的dtype、shape与cpp/operators中的同名算子一致。
CPU前向算法验证，非训练反向或硬件比特对齐模型。"""
import math
from typing import Optional
import torch
from ..native import invoke, pointer as p
from ._validation import tensor, affine

@torch.library.custom_op('algosim::embedding', mutates_args=(), device_types='cpu')
def embedding_i64_BT_fp16_VC_to_BTC(
    token_ids_i64_BT: torch.Tensor,
    weight_fp16_VC: torch.Tensor,
) -> torch.Tensor:
    """ids为CPU INT64任意shape；weight为CPU FP16 [V,D]。
输出FP16 [*ids.shape,D]，逐行拷贝；ids必须处于[0,V)。
只检查所查权重行，避免每次扫描完整词表；无浮点乘加。"""
    weight_fp16_VC = tensor(weight_fp16_VC, 'weight', finite=False)
    if token_ids_i64_BT.device.type != 'cpu' or token_ids_i64_BT.dtype != torch.int64 or token_ids_i64_BT.numel() == 0 or (weight_fp16_VC.ndim != 2):
        raise ValueError('Embedding requires CPU int64 ids and FP16 weight[V,D]')
    token_ids_i64_BT = token_ids_i64_BT.contiguous()
    V, D = weight_fp16_VC.shape
    if bool((token_ids_i64_BT < 0).any()) or bool((token_ids_i64_BT >= V).any()):
        raise ValueError('Token ID out of range')
    if not bool(torch.isfinite(weight_fp16_VC[token_ids_i64_BT.reshape(-1)]).all()):
        raise ValueError('Selected embedding row contains nonfinite values')
    # 不复制完整的FP32词表；先通过PyTorch公共索引接口提取本次需要的行，
    # 再交给通用原生算子执行行查找。
    # 这样只需处理当前token使用的词表行，不必为44个ID展开151936×1024的完整矩阵。
    unique, inverse = torch.unique(token_ids_i64_BT, return_inverse=True)
    weight = weight_fp16_VC[unique].float().contiguous()
    ids = inverse.contiguous()
    y = torch.empty((*ids.shape, D), dtype=torch.float32)
    invoke('as_embedding', ids.numel(), unique.numel(), D, p(ids), p(weight), p(y))
    return y.to(torch.float16)

@embedding_i64_BT_fp16_VC_to_BTC.register_fake
def _fake_embedding_i64_BT_fp16_VC_to_BTC(token_ids_i64_BT, weight_fp16_VC):
    return weight_fp16_VC.new_empty((*token_ids_i64_BT.shape, weight_fp16_VC.shape[1]))
