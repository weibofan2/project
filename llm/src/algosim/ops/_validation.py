import torch


def parameter(value, D, name):
    """检查可选的缩放或平移向量，并使用PyTorch转换为FP32。"""
    if value is None:
        return None
    if value.device.type != 'cpu' or value.dtype not in (torch.float16, torch.float32):
        raise TypeError(f'{name} must be CPU float16 or float32')
    if value.requires_grad or value.ndim != 1 or value.numel() != D:
        raise ValueError(f'{name} must be an inference vector [{D}]')
    if not bool(torch.isfinite(value).all()):
        raise ValueError(f'{name} contains nonfinite values')
    return value.float().contiguous()

def tensor(x, name='input', finite=True):
    if x.device.type != 'cpu' or x.dtype != torch.float16:
        raise TypeError(f'{name} must be a CPU float16 tensor')
    if x.requires_grad:
        raise ValueError('Algorithm Simulator supports forward inference only')
    if x.numel() == 0:
        raise ValueError(f'{name} is empty')
    if finite and (not bool(torch.isfinite(x).all())):
        raise ValueError(f'{name} contains nonfinite values')
    return x.contiguous()

def affine(x, n, name):
    if x is None:
        return None
    x = tensor(x, name)
    if x.ndim != 1 or x.numel() != n:
        raise ValueError(f'{name} must have shape [{n}]')
    return x
