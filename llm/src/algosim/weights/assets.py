"""模型资产预处理：官方原始张量TXT与反量化FP16 BIN。
两类文件均使用Lxx_syy_Operator_role命名，checkpoint键保留在manifest中。
原始TXT按行主序展开，每行一个值，头部记录可恢复的dtype和shape。
打包INT32保留原始有符号整数值，不将其冒充已解包权重。"""
from pathlib import Path
import json, hashlib, os
import numpy as np
import torch
from safetensors import safe_open
from .quantization import QuantSpec, adapter
from ..io.naming import weight_path, weight_identity

def sha_file(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

def raw_txt(path, tensor):
    array = tensor.detach().cpu().contiguous().numpy()
    meta = {'shape': list(array.shape), 'dtype': str(array.dtype), 'layout': 'row-major', 'representation': 'original checkpoint tensor, NOT dequantized'}
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.txt.tmp')
    with tmp.open('w', encoding='utf-8', newline='\n') as f:
        f.write('# ' + json.dumps(meta) + '\n')
        flat = array.reshape(-1)
        fmt = '%d' if np.issubdtype(array.dtype, np.integer) else '%.9g'
        for start in range(0, flat.size, 131072):
            np.savetxt(f, flat[start:start + 131072], fmt=fmt)
    os.replace(tmp, path)
    return {'path': str(path), 'shape': list(array.shape), 'dtype': str(array.dtype), 'sha256': sha_file(path)}

def fp16_bin(root, key, weight):
    array = weight.detach().cpu().contiguous().numpy().astype('<f2', copy=False)
    if not np.isfinite(array).all():
        raise ValueError(f'{key} contains nonfinite data')
    rel = weight_path(key, 'fp16')
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.bin.tmp')
    array.tofile(tmp)
    os.replace(tmp, path)
    return {'path': rel.as_posix(), 'shape': list(array.shape), 'dtype': 'float16', 'byte_order': 'little', 'layout': 'NK' if array.ndim == 2 else 'D', 'bytes': array.nbytes, 'sha256': sha_file(path)}

def prepare_qwen(checkpoint, output, layers=28, export_txt=True):
    checkpoint = Path(checkpoint).resolve()
    root = Path(output).resolve()
    root.mkdir(parents=True, exist_ok=True)
    cfg = json.loads(checkpoint.with_name('config.json').read_text(encoding='utf-8'))
    q = cfg.get('quantization_config', {})
    if cfg.get('model_type') != 'qwen3' or q.get('quant_method') != 'gptq' or q.get('checkpoint_format') != 'gptq':
        raise ValueError('This importer requires Qwen3 GPTQ v1 safetensors; other formats need their own adapter')
    if not 1 <= layers <= cfg['num_hidden_layers']:
        raise ValueError('Invalid layer limit')
    if not cfg.get('tie_word_embeddings') or q.get('lm_head') is not False:
        raise NotImplementedError('This Qwen importer expects tied unquantized LM Head')
    if cfg.get('attention_bias') or cfg.get('rope_scaling') is not None:
        raise NotImplementedError('This validated Qwen path expects bias-free attention and default RoPE')
    spec = QuantSpec('gptq_v1', q['bits'], q['group_size'])
    records = {}
    raw = {}
    selected = set()
    keys = None
    with safe_open(str(checkpoint), framework='pt', device='cpu') as f:
        keys = set(f.keys())
        for l in range(layers):
            prefix = f'model.layers.{l}.'
            for key in sorted((k for k in keys if k.startswith(prefix) and k.endswith('.qweight'))):
                base = key[:-8]
                qw = f.get_tensor(key)
                qz = f.get_tensor(base + '.qzeros')
                sc = f.get_tensor(base + '.scales')
                K = qw.shape[0] * (32 // spec.bits)
                gi = f.get_tensor(base + '.g_idx') if base + '.g_idx' in keys else torch.zeros(K, dtype=torch.int32) if spec.group_size == -1 else torch.arange(K, dtype=torch.int32) // spec.group_size
                decoded = adapter('gptq_v1').decode(qw, qz, sc, gi, spec)
                records[base + '.weight'] = fp16_bin(root, base + '.weight', decoded)
                records[base + '.weight'].update(source_quantization=spec.__dict__, source_tensors=[base + '.' + role for role in ('qweight', 'qzeros', 'scales', 'g_idx') if base + '.' + role in keys], g_idx_source='checkpoint' if base + '.g_idx' in keys else 'sequential_generated')
                selected.update(records[base + '.weight']['source_tensors'])
            for key in sorted((k for k in keys if k.startswith(prefix) and (not k.endswith(('.qweight', '.qzeros', '.scales', '.g_idx'))))):
                t = f.get_tensor(key)
                if t.dtype != torch.float16:
                    raise NotImplementedError(f'Unexpected non-FP16 ordinary weight {key}: {t.dtype}')
                records[key] = fp16_bin(root, key, t)
                selected.add(key)
            print(f'FP16 export L{l:02d} complete', flush=True)
        for key in ['model.embed_tokens.weight', 'model.norm.weight']:
            t = f.get_tensor(key)
            if t.dtype != torch.float16:
                raise ValueError(f'Expected FP16 {key}')
            records[key] = fp16_bin(root, key, t)
            selected.add(key)
        records['lm_head.weight'] = {'alias_of': 'model.embed_tokens.weight', 'tied': True}
        if 'lm_head.weight' in keys:
            if not torch.equal(f.get_tensor('lm_head.weight'), f.get_tensor('model.embed_tokens.weight')):
                raise ValueError('Declared tied weights differ')
            selected.add('lm_head.weight')
        if export_txt:
            total = len(selected)
            for index, key in enumerate(sorted(selected), 1):
                path = root / weight_path(key, 'original_txt')
                raw[key] = raw_txt(path, f.get_tensor(key))
                raw[key]['path'] = path.relative_to(root).as_posix()
                if index % 20 == 0 or index == total:
                    print(f'Original TXT {index}/{total}', flush=True)
    manifest = {'schema_version': 2, 'naming_schema': 'Lxx_syy_Operator_role', 'source_checkpoint': str(checkpoint), 'source_sha256': sha_file(checkpoint), 'model_config': cfg, 'layers_exported': layers, 'quantization': spec.__dict__, 'runtime_quantization': False, 'runtime_dtype': 'float16', 'tensor_layout': 'Linear weight [N,K], little endian FP16 BIN', 'weights': records, 'original_tensors': raw, 'raw_txt_exported': export_txt, 'scope': 'Qwen3 GPTQ v1 importer; no ONNX/GGUF/PTH graph-import claim'}
    (root / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    (root / 'config.json').write_text(json.dumps(cfg, indent=2), encoding='utf-8')
    from .indexes import write_weight_indexes
    write_weight_indexes(root, manifest)
    return manifest

class WeightStore:
    """读取已离线处理的FP16二进制权重；运行时不再解包或反量化。"""

    def __init__(self, root):
        self.root = Path(root)
        self.manifest = json.loads((self.root / 'manifest.json').read_text(encoding='utf-8'))
        self.config = self.manifest['model_config']
        if self.manifest.get('runtime_quantization') is not False:
            raise ValueError('Compute path requires preprocessed FP16 assets')

    def get(self, key):
        record = self.manifest['weights'][key]
        if 'alias_of' in record:
            return self.get(record['alias_of'])
        path = self.root / record['path']
        shape = record['shape']
        if path.stat().st_size != record['bytes']:
            raise ValueError(f'Bad weight file size: {path}')
        return torch.from_numpy(np.fromfile(path, dtype='<f2').reshape(shape))
