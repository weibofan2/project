"""离线导出Qwen3 GPTQ v1权重并复制官方Tokenizer资产；不下载模型。"""
from pathlib import Path
import argparse,sys,shutil
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'src'))

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',type=Path,required=True)
    parser.add_argument('--output',type=Path,default=ROOT/'models/qwen3_fp16')
    parser.add_argument('--tokenizer-output',type=Path,default=ROOT/'models/qwen3_tokenizer')
    parser.add_argument('--no-txt',action='store_true',help='跳过原张量可读TXT，仅用于小体积部署；默认保留TXT')
    args=parser.parse_args()
    from algosim.weights.assets import prepare_qwen
    prepare_qwen(args.checkpoint,args.output,28,not args.no_txt)
    args.tokenizer_output.mkdir(parents=True,exist_ok=True)
    for name in ['tokenizer.json','tokenizer_config.json','config.json','vocab.json','merges.txt']:
        source=args.checkpoint.parent/name
        if source.is_file():shutil.copy2(source,args.tokenizer_output/name)
    print('模型资产已准备；请填写llm/config.local.json中的model_dir与tokenizer_dir')

if __name__=='__main__':main()
