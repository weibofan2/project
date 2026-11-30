"""原data/Lxx_syy命名规则的唯一映射定义。"""
import re
from pathlib import Path
OPS = ('RMSNorm', 'QProj', 'KProj', 'VProj', 'QRMSNorm', 'KRMSNorm', 'RoPE', 'KVCache', 'QKMatMul', 'ScaleMask', 'Softmax', 'AttentionV', 'MergeHeads', 'OProj', 'AttentionResidual', 'PostRMSNorm', 'GateProj', 'UpProj', 'SiLU', 'ElementwiseMul', 'DownProj', 'MLPResidual')
MODULES = {'input_layernorm': 0, 'self_attn.q_proj': 1, 'self_attn.k_proj': 2, 'self_attn.v_proj': 3, 'self_attn.q_norm': 4, 'self_attn.k_norm': 5, 'self_attn.o_proj': 13, 'post_attention_layernorm': 15, 'mlp.gate_proj': 16, 'mlp.up_proj': 17, 'mlp.down_proj': 20}
EXTRA = {(28, 0): 'FinalRMSNorm', (29, 0): 'LMHead', (30, 0): 'LogitsSoftmax', (30, 1): 'Sampling', (30, 2): 'CrossEntropy'}

def stage(layer, step=0):
    if not isinstance(layer, int) or not isinstance(step, int):
        raise ValueError('Integer stage required')
    if 0 <= layer < 28 and 0 <= step < len(OPS):
        return (f'L{layer:02d}_s{step:02d}', OPS[step])
    if (layer, step) in EXTRA:
        return (f'L{layer:02d}_s{step:02d}', EXTRA[layer, step])
    raise ValueError(f'Unknown stage {layer}/{step}')

def filename(stage_id, op, role, extension='bin'):
    if not re.fullmatch('(L\\d{2}|PRE)_s\\d{2}', stage_id):
        raise ValueError('Invalid stage ID')
    if not re.fullmatch('[A-Za-z][A-Za-z0-9]*', op):
        raise ValueError('Invalid operator name')
    if not re.fullmatch('[a-z][a-z0-9_]*', role):
        raise ValueError('Invalid artifact role')
    if extension not in ('bin', 'txt', 'json'):
        raise ValueError('Invalid extension')
    return f'{stage_id}_{op}_{role}.{extension}'

def weight_identity(key):
    if key == 'model.embed_tokens.weight':
        return ('PRE_s01', 'embedding', 'weight')
    if key == 'model.norm.weight':
        return ('L28_s00', 'FinalRMSNorm', 'weight')
    if key == 'lm_head.weight':
        return ('L29_s00', 'LMHead', 'weight')
    m = re.fullmatch('model\\.layers\\.(\\d+)\\.(.+)\\.(weight|bias|qweight|qzeros|scales|g_idx)', key)
    if not m or m[2] not in MODULES:
        raise ValueError(f'Unmapped checkpoint tensor: {key}')
    sid, op = stage(int(m[1]), MODULES[m[2]])
    return (sid, op, m[3])

def weight_path(key, kind='fp16'):
    if kind not in ('fp16', 'original_txt'):
        raise ValueError('Unknown weight representation')
    sid, op, role = weight_identity(key)
    return Path(kind) / sid / filename(sid, op, role, 'bin' if kind == 'fp16' else 'txt')
