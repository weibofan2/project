"""Qwen3离线FP16权重 + 自写C++算子，支持单轮prefill及KV缓存decode。
Tokenizer使用官方本地资产封装，不调用云端模型或Transformers模型推理。
"""
from dataclasses import dataclass
from pathlib import Path
import json
import torch
from algosim import ops
from algosim.weights.assets import WeightStore


@dataclass(frozen=True)
class Settings:
    model_dir:Path
    tokenizer_dir:Path
    max_new_tokens:int=64
    max_context:int=512
    threads:int=4
    system_prompt:str='你是本地语音助手，请用简短自然的中文回答。'

    @classmethod
    def load(cls,path):
        path=Path(path).resolve()
        if not path.is_file():
            raise FileNotFoundError(f'缺少本机LLM配置：{path}；复制llm/config.example.json为config.local.json并填写模型路径')
        data=json.loads(path.read_text(encoding='utf-8'))
        def directory(name):
            value=data.get(name)
            if not isinstance(value,str) or not value:raise ValueError('配置需要'+name)
            p=Path(value).expanduser()
            return (p if p.is_absolute() else path.parent/p).resolve()
        integers={}
        for key,default,low,high in [('max_new_tokens',64,1,1024),('max_context',512,2,40960),('threads',4,1,64)]:
            value=data.get(key,default)
            if type(value) is not int or not low<=value<=high:raise ValueError(f'{key}超出范围[{low},{high}]')
            integers[key]=value
        if integers['max_new_tokens']>=integers['max_context']:raise ValueError('max_context必须大于max_new_tokens')
        prompt=data.get('system_prompt',cls.system_prompt)
        if not isinstance(prompt,str):raise ValueError('system_prompt必须是字符串')
        return cls(directory('model_dir'),directory('tokenizer_dir'),**integers,system_prompt=prompt)


class FrameworkTokenizer:
    """官方词表/合并规则/对话模板的框架适配，禁止下载与远程代码。"""
    def __init__(self,root):
        from transformers import AutoTokenizer
        root=Path(root)
        for filename in ['tokenizer.json','tokenizer_config.json']:
            if not (root/filename).is_file():raise FileNotFoundError(root/filename)
        self.tokenizer=AutoTokenizer.from_pretrained(str(root),local_files_only=True,trust_remote_code=False)
        if self.tokenizer.eos_token_id is None:raise ValueError('Tokenizer缺少EOS')
        self.stop_ids={self.tokenizer.eos_token_id}
        end=self.tokenizer.convert_tokens_to_ids('<|endoftext|>')
        if isinstance(end,int) and end>=0:self.stop_ids.add(end)

    def encode_messages(self,text,system_prompt):
        messages=[{'role':'system','content':system_prompt},{'role':'user','content':text}]
        encoded=self.tokenizer.apply_chat_template(messages,tokenize=True,
            add_generation_prompt=True,enable_thinking=False)
        # Transformers版本有的返回list，有的返回BatchEncoding。
        ids=encoded['input_ids'] if hasattr(encoded,'keys') else encoded
        if not isinstance(ids,list) or not ids or any(type(x) is not int for x in ids):
            raise ValueError('Tokenizer返回的input_ids格式无效')
        return ids

    def decode(self,ids):
        return self.tokenizer.decode(ids,skip_special_tokens=True,clean_up_tokenization_spaces=False)


class QwenSession:
    """权重一次载入，KV保留在内存，prefill和decode共用同一层函数。"""
    @classmethod
    def from_assets(cls,root,max_context):
        return cls(WeightStore(root),max_context)

    def __init__(self,store,max_context):
        self.config=cfg=store.config
        if cfg.get('model_type')!='qwen3' or cfg.get('rope_scaling') is not None or cfg.get('attention_bias'):
            raise ValueError('当前推理接口仅支持默认RoPE、无bias的Qwen3')
        self.layers_count=cfg['num_hidden_layers'];self.D=cfg['hidden_size']
        self.HQ=cfg['num_attention_heads'];self.HK=cfg['num_key_value_heads'];self.HD=cfg['head_dim']
        if store.manifest['layers_exported']!=self.layers_count:raise ValueError('需准备全部Decoder权重')
        if not 1<=max_context<=cfg['max_position_embeddings']:raise ValueError('上下文容量超出模型范围')
        self.max_context=max_context
        self.embedding=store.get('model.embed_tokens.weight')
        self.final_norm=store.get('model.norm.weight')
        head_record=store.manifest['weights']['lm_head.weight']
        self.head=self.embedding if head_record.get('alias_of')=='model.embed_tokens.weight' else store.get('lm_head.weight')
        expected={'input_layernorm.weight':(self.D,),
          'self_attn.q_proj.weight':(self.HQ*self.HD,self.D),
          'self_attn.k_proj.weight':(self.HK*self.HD,self.D),
          'self_attn.v_proj.weight':(self.HK*self.HD,self.D),
          'self_attn.q_norm.weight':(self.HD,),'self_attn.k_norm.weight':(self.HD,),
          'self_attn.o_proj.weight':(self.D,self.HQ*self.HD),
          'post_attention_layernorm.weight':(self.D,),
          'mlp.gate_proj.weight':(cfg['intermediate_size'],self.D),
          'mlp.up_proj.weight':(cfg['intermediate_size'],self.D),
          'mlp.down_proj.weight':(self.D,cfg['intermediate_size'])}
        self.weights=[]
        for index in range(self.layers_count):
            weights={key:store.get(f'model.layers.{index}.{key}') for key in expected}
            for key,shape in expected.items():
                if tuple(weights[key].shape)!=shape:raise ValueError(f'权重形状不匹配：L{index}/{key}')
            self.weights.append(weights)
        if tuple(self.embedding.shape)!=(cfg['vocab_size'],self.D) or self.head.shape!=self.embedding.shape:
            raise ValueError('Embedding/LMHead形状不匹配')
        self.inverse_frequency=1/(cfg['rope_theta']**(torch.arange(0,self.HD,2).float()/self.HD))
        self.reset()

    def reset(self):
        self.length=0;self.cache=[None]*self.layers_count

    def norm(self,x,weight):
        return ops.rmsnorm_fp16_RD_to_RD(x,weight,eps=self.config['rms_norm_eps'],round_before_affine=True)

    @staticmethod
    def linear(x,weight):
        return ops.conv_linear_fp16_BTC_or_BCHW_to_BTO_or_BOHW(x,weight,MODE=ops.MODE_LINEAR)

    @torch.inference_mode()
    def forward(self,token_ids):
        if not token_ids or len(token_ids)>self.max_context-self.length:raise ValueError('KV缓存容量不足或输入为空')
        ids=torch.tensor([token_ids],dtype=torch.int64)
        hidden=ops.embedding_i64_BT_fp16_VC_to_BTC(ids,self.embedding)
        T=ids.shape[1];positions=torch.arange(self.length,self.length+T).float()
        angles=positions[:,None]*self.inverse_frequency[None,:]
        angles=torch.cat([angles,angles],dim=-1)[None]
        cosine=angles.cos().half();sine=angles.sin().half();next_cache=[]
        for index,w in enumerate(self.weights):
            residual=hidden;x=self.norm(hidden,w['input_layernorm.weight'])
            q=ops.split_heads_fp16_BTC_to_BHTD(self.linear(x,w['self_attn.q_proj.weight']),self.HQ)
            k=ops.split_heads_fp16_BTC_to_BHTD(self.linear(x,w['self_attn.k_proj.weight']),self.HK)
            v=ops.split_heads_fp16_BTC_to_BHTD(self.linear(x,w['self_attn.v_proj.weight']),self.HK)
            q=self.norm(q,w['self_attn.q_norm.weight']);k=self.norm(k,w['self_attn.k_norm.weight'])
            q=ops.rope_fp16_BHTD_BTD_to_BHTD(q,cosine,sine)
            k=ops.rope_fp16_BHTD_BTD_to_BHTD(k,cosine,sine)
            previous=self.cache[index]
            k,v=ops.kv_cache_fp16_BHPD_BHTD_to_BHSD(k,v,*(previous or (None,None)))
            next_cache.append((k,v))
            scores=ops.qk_matmul_fp16_BHTD_BHSD_to_BHTS(q,k)
            scores=ops.scale_mask_fp16_BHTS_to_BHTS(scores,self.HD**-.5,self.length)
            probability=ops.softmax_fp16_RS_to_RS(scores)
            context=ops.attention_v_fp16_BHTS_BHSD_to_BHTD(probability,v)
            merged=ops.merge_heads_fp16_BHTD_to_BTC(context)
            projected=self.linear(merged,w['self_attn.o_proj.weight'])
            hidden=ops.add_fp16_N_N_to_N(residual,projected);residual=hidden
            x=self.norm(hidden,w['post_attention_layernorm.weight'])
            gate=ops.silu_fp16_N_to_N(self.linear(x,w['mlp.gate_proj.weight']))
            up=self.linear(x,w['mlp.up_proj.weight'])
            product=ops.multiply_fp16_N_N_to_N(gate,up)
            hidden=ops.add_fp16_N_N_to_N(residual,self.linear(product,w['mlp.down_proj.weight']))
        logits=self.linear(self.norm(hidden[:,-1:,:].contiguous(),self.final_norm),self.head)
        self.length+=T;self.cache=next_cache
        return logits[0,0]

    @torch.inference_mode()
    def generate(self,prompt_ids,max_new_tokens,stop_ids):
        if not 1<=max_new_tokens or len(prompt_ids)+max_new_tokens>self.max_context:
            raise ValueError('生成长度或上下文长度不合法')
        self.reset();logits=self.forward(prompt_ids);generated=[];stopped=False
        for index in range(max_new_tokens):
            token=int(logits.argmax())
            if token in stop_ids:stopped=True;break
            generated.append(token)
            if index+1<max_new_tokens:logits=self.forward([token])
        return generated,stopped
