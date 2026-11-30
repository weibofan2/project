"""C main的LLM进程入口：stdin接收UTF-8文本，stdout只返回回答。"""
from pathlib import Path
import os,sys,json

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'src'))
sys.path.insert(0,str(ROOT))

def main():
    from runtime import Settings,QwenSession,FrameworkTokenizer
    # Config is local data, no remote downloads or model Python execution.
    cfg=Settings.load(Path(os.environ.get('LLM_CONFIG',ROOT/'config.local.json')))
    prompt=sys.stdin.buffer.read(16385)
    if len(prompt)>16384:raise ValueError('识别文本超过16384字节')
    text=prompt.decode('utf-8',errors='strict').strip()
    if not text:raise ValueError('没有可用的ASR文本')
    import torch
    torch.set_num_threads(cfg.threads)
    from algosim.native import set_threads
    set_threads(cfg.threads)
    tokenizer=FrameworkTokenizer(cfg.tokenizer_dir)
    ids=tokenizer.encode_messages(text,cfg.system_prompt)
    if len(ids)+cfg.max_new_tokens>cfg.max_context:
        raise ValueError('输入超过配置的上下文容量，请缩短文本或调整max_context')
    session=QwenSession.from_assets(cfg.model_dir,cfg.max_context)
    tokens,stopped=session.generate(ids,cfg.max_new_tokens,tokenizer.stop_ids)
    response=tokenizer.decode(tokens).strip()
    if not response or '\x00' in response:raise RuntimeError('LLM未生成可用的UTF-8回答文本')
    print('[LLM] tokens=%d, stopped=%s'%(len(tokens),stopped),file=sys.stderr,flush=True)
    sys.stdout.buffer.write(response.encode('utf-8'));sys.stdout.buffer.flush()

if __name__=='__main__':
    try:main()
    except Exception as error:
        print('[LLM] '+str(error),file=sys.stderr,flush=True)
        raise SystemExit(1)
