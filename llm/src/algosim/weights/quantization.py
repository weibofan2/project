"""离线量化适配器，不由C++数值算子导入。
方案注册表支持扩展，仅接受已声明并验证的格式。"""
from dataclasses import dataclass
import math
import torch

@dataclass(frozen=True)
class QuantSpec:
    scheme: str
    bits: int
    group_size: int
    zero_offset: int = 1
ADAPTERS = {}

def register(name):

    def decorator(cls):
        ADAPTERS[name] = cls
        return cls
    return decorator

@register('gptq_v1')
class GPTQV1:
    """处理无符号打包编码，仅使用GPTQ v1的零点偏移+1约定。
    qweight[K/pack,N]、qzeros[G,N/pack]、scales[G,N]、g_idx[K]。
    先计算整数编码与零点之差，再做FP16乘法，返回Linear使用的FP16 [N,K]权重。
    支持g_idx任意合法分组顺序。"""

    def decode(self, qweight, qzeros, scales, g_idx, spec):
        if spec.bits not in (4, 8) or spec.zero_offset != 1:
            raise ValueError('GPTQ v1 adapter supports 4/8 bits and qzeros offset +1')
        pack = 32 // spec.bits
        mask = (1 << spec.bits) - 1
        if qweight.ndim != 2 or qweight.dtype != torch.int32 or qzeros.dtype != torch.int32 or (g_idx.dtype != torch.int32):
            raise ValueError('Invalid GPTQ integer tensors')
        K, N = (qweight.shape[0] * pack, qweight.shape[1])
        G = scales.shape[0]
        if scales.dtype != torch.float16 or tuple(scales.shape) != (G, N) or tuple(qzeros.shape) != (G, N // pack) or N % pack or (tuple(g_idx.shape) != (K,)):
            raise ValueError('GPTQ shape/dtype mismatch')
        expected = 1 if spec.group_size == -1 else math.ceil(K / spec.group_size) if spec.group_size > 0 else -1
        if G != expected:
            raise ValueError('Quantization group count disagrees with metadata')
        if not bool(((g_idx >= 0) & (g_idx < G)).all()) or not bool(torch.isfinite(scales).all()) or (not bool((scales > 0).all())):
            raise ValueError('Invalid scale or g_idx range')
        shifts = torch.arange(pack, dtype=torch.int64) * spec.bits
        codes = (qweight.long()[:, None, :] >> shifts[None, :, None] & mask).reshape(K, N)
        zeros = (qzeros.long()[:, :, None] >> shifts[None, None, :] & mask).reshape(G, N) + spec.zero_offset
        groups = g_idx.long()
        weight = (codes - zeros[groups]).half() * scales[groups]
        if not bool(torch.isfinite(weight).all()):
            raise ValueError('Nonfinite dequantized weight')
        return weight.T.contiguous()

@register('symmetric_int8')
class SymmetricInt8:
    """按输出通道进行对称INT8离线编码和解码的独立示例。"""

    def encode(self, weight):
        if weight.ndim != 2 or not bool(torch.isfinite(weight).all()):
            raise ValueError('Expected finite [N,K] weight')
        scale = weight.float().abs().amax(-1, keepdim=True) / 127
        scale = torch.where(scale == 0, torch.ones_like(scale), scale)
        codes = torch.round(weight.float() / scale).clamp(-127, 127).to(torch.int8)
        return (codes, scale)

    def decode(self, codes, scales):
        if codes.dtype != torch.int8 or scales.shape != (codes.shape[0], 1) or (not bool((scales > 0).all())):
            raise ValueError('Invalid symmetric int8 data')
        return (codes.float() * scales.float()).half()

def adapter(name):
    if name not in ADAPTERS:
        raise NotImplementedError(f'Quantization adapter {name!r} is not implemented; supported: {list(ADAPTERS)}')
    return ADAPTERS[name]()
