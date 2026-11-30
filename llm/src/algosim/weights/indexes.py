"""为每个算子生成权重manifest，保持原data目录的命名格式。"""
from pathlib import Path
import json
from ..io.naming import weight_identity, filename

def write_weight_indexes(root, manifest):
    root = Path(root)
    groups = {}
    for group, representation in [('weights', 'fp16'), ('original_tensors', 'original_txt')]:
        for key, rec in manifest[group].items():
            sid, op, role = weight_identity(key)
            if 'alias_of' in rec:
                folder = root / representation / sid
                folder.mkdir(parents=True, exist_ok=True)
                (folder / filename(sid, op, 'weight_reference', 'json')).write_text(json.dumps({'key': key, 'alias_of': rec['alias_of'], 'physical_record': manifest['weights'][rec['alias_of']], 'duplicates_weight': False}, indent=2), encoding='utf-8')
                continue
            folder = (root / rec['path']).parent
            entry = groups.setdefault(folder, {'stage_id': sid, 'operator': op, 'representation': representation, 'byte_order': 'little' if representation == 'fp16' else 'text', 'files': {}})
            entry['files'][Path(rec['path']).name] = {**rec, 'checkpoint_key': key, 'role': role}
    for folder, entry in groups.items():
        (folder / 'manifest.json').write_text(json.dumps(entry, ensure_ascii=False, indent=2), encoding='utf-8')
    return len(groups)
