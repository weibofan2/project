"""只依赖公共库的C++算子所使用的轻量C ABI连接层。
PyTorch负责数据类型转换；C++通常接收FP32缓冲；同门共享norm按原接口接收FP16激活和FP32 gamma/beta。
Python自定义算子通过torch.library注册。
第一阶段不实现训练反向或硬件近似浮点路径。"""
from pathlib import Path
import ctypes as C
import os, subprocess, platform, json, shutil
ROOT = Path(__file__).resolve().parents[2]
SOURCES = json.loads((ROOT / 'cpp/sources.json').read_text(encoding='utf-8'))['sources']
_dll = None
_dll_directories = []

def compiler_path():
    """同门原始_Float16源码需要GCC/Clang；不再改写类型以迁就MSVC。"""
    requested=os.environ.get('ALGOSIM_CXX') or os.environ.get('CXX')
    if requested:
        candidate=shutil.which(requested) or requested
    else:
        candidate=shutil.which('g++')
        if not candidate and os.name=='nt':candidate=r'C:\msys64\ucrt64\bin\g++.exe'
    if not candidate or not Path(candidate).is_file():
        raise RuntimeError('需要支持_Float16的GCC/Clang；设置ALGOSIM_CXX为编译器路径')
    return Path(candidate).resolve()


def build(force=False,debug=False):
    out=ROOT/'build/native'/('debug' if debug else 'release')
    out.mkdir(parents=True,exist_ok=True)
    library=out/('algosim_cpu.dll' if os.name=='nt' else 'libalgosim_cpu.so')
    dependencies=list((ROOT/'cpp').rglob('*.h'))+[ROOT/s for s in SOURCES]+[ROOT/'cpp/sources.json',Path(__file__)]
    compiler=compiler_path()
    if not force and library.exists() and all(p.stat().st_mtime<=library.stat().st_mtime for p in dependencies):
        return library
    flags=['-O0','-g'] if debug else ['-O2']
    command=[str(compiler),'-std=c++17',*flags,'-shared','-fopenmp',
             '-fno-fast-math','-ffp-contract=off','-finput-charset=UTF-8']
    if os.name=='nt':command+=['-static-libgcc','-static-libstdc++']
    else:command+=['-fPIC']
    environment=os.environ.copy();environment.update(TMP=str(out),TEMP=str(out))
    subprocess.run([*command,*[str(ROOT/s) for s in SOURCES],'-o',str(library)],
                   cwd=ROOT,env=environment,check=True)
    (out/'compiler.json').write_text(json.dumps({'compiler':str(compiler),'flags':command,
        'peer_half_type':'_Float16','peer_source':'cpp/operators/norm.cpp',
        'peer_source_unchanged':True},ensure_ascii=False,indent=2),encoding='utf-8')
    return library


def lib():
    global _dll, _dll_directories
    if _dll is None:
        library=build()
        if os.name=='nt':
            _dll_directories.append(os.add_dll_directory(str(compiler_path().parent)))
        _dll = C.CDLL(str(library))
        P = C.c_void_p
        I = C.c_int
        F = C.c_float
        U = C.c_uint
        signatures = {
            'as_threads': [I],
            'as_conv_linear': [U]*14 + [P]*4 + [I],
            'as_linear_naive': [U]*3 + [P]*3,
            'as_norm': [U,U,F,P,P,P,P,I],
            'as_l2norm': [U,U,F,P,P,P,P],
            'as_conv1d': [U]*9 + [P]*4,
            'as_softmax': [U,U,P,P],
            'as_elementwise': [C.c_size_t,P,P,P,I],
            'as_rope': [U]*4 + [P]*5,
            'as_embedding': [U]*3 + [P]*3,
            'as_qk': [U]*6 + [P]*3,
            'as_scale_mask': [U]*4 + [F,I,P,P],
            'as_attention_v': [U]*6 + [P]*3,
            'as_kv_cache': [U]*5 + [P]*6,
            'as_split_heads': [U]*4 + [P]*2,
            'as_merge_heads': [U]*4 + [P]*2,
        }
        _dll.as_error.restype = C.c_char_p
        _dll.as_abi.restype = I
        if _dll.as_abi() != 5:
            raise RuntimeError('C ABI version mismatch; rebuild native library')
        for name, args in signatures.items():
            fn = getattr(_dll, name)
            fn.argtypes = args
            fn.restype = I
    return _dll

def invoke(name, *args):
    dll = lib()
    if getattr(dll, name)(*args) != 0:
        raise RuntimeError(dll.as_error().decode('utf-8', errors='replace'))

def pointer(t):
    return None if t is None else t.data_ptr()

def set_threads(n=4):
    invoke('as_threads', int(n))
