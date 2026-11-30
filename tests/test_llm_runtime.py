"""LLM集成测试：小模型缓存与全上下文等价、独立PyTorch公式、配置边界。"""
from pathlib import Path
import json,sys,tempfile,unittest
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'llm/src'));sys.path.insert(0,str(ROOT/'llm'))
import torch
from runtime import Settings,QwenSession
from algosim.native import set_threads


class TinyStore:
    def __init__(self):
        torch.manual_seed(30)
        self.config={'model_type':'qwen3','hidden_size':16,'intermediate_size':24,
          'num_hidden_layers':2,'num_attention_heads':4,'num_key_value_heads':2,
          'head_dim':4,'rms_norm_eps':1e-6,'rope_theta':1000000,
          'rope_scaling':None,'attention_bias':False,'vocab_size':31,'max_position_embeddings':64}
        self.manifest={'layers_exported':2,'weights':{'lm_head.weight':{'alias_of':'model.embed_tokens.weight'}}}
        self.weights={'model.embed_tokens.weight':(torch.randn(31,16)*.1).half(),
                      'model.norm.weight':torch.ones(16).half()}
        for l in range(2):
            shapes={'input_layernorm.weight':(16,),'self_attn.q_proj.weight':(16,16),
              'self_attn.k_proj.weight':(8,16),'self_attn.v_proj.weight':(8,16),
              'self_attn.q_norm.weight':(4,),'self_attn.k_norm.weight':(4,),
              'self_attn.o_proj.weight':(16,16),'post_attention_layernorm.weight':(16,),
              'mlp.gate_proj.weight':(24,16),'mlp.up_proj.weight':(24,16),'mlp.down_proj.weight':(16,24)}
            for key,shape in shapes.items():
                self.weights[f'model.layers.{l}.{key}']=torch.ones(shape).half() if len(shape)==1 else (torch.randn(shape)*.05).half()
    def get(self,key):return self.weights[key]


def torch_reference(store,ids):
    """独立全上下文PyTorch公式，不调用C++或Session.forward。"""
    c=store.config;w=store.weights;T=len(ids)
    def norm(x,g):
        f=x.float();return (f*torch.rsqrt(f.square().mean(-1,keepdim=True)+1e-6)).half()*g
    def linear(x,key):return torch.nn.functional.linear(x,w[key])
    x=w['model.embed_tokens.weight'][torch.tensor([ids])]
    inv=1/(c['rope_theta']**(torch.arange(0,4,2).float()/4));angle=torch.arange(T).float()[:,None]*inv
    a=torch.cat([angle,angle],-1)[None,None];co=a.cos().half();si=a.sin().half()
    def rotate(z):return z*co+torch.cat([-z[...,2:],z[...,:2]],-1)*si
    for l in range(2):
        p=f'model.layers.{l}.';residual=x;n=norm(x,w[p+'input_layernorm.weight'])
        q=linear(n,p+'self_attn.q_proj.weight').reshape(1,T,4,4).transpose(1,2)
        k=linear(n,p+'self_attn.k_proj.weight').reshape(1,T,2,4).transpose(1,2)
        v=linear(n,p+'self_attn.v_proj.weight').reshape(1,T,2,4).transpose(1,2)
        q=rotate(norm(q,w[p+'self_attn.q_norm.weight']));k=rotate(norm(k,w[p+'self_attn.k_norm.weight']))
        k=k.repeat_interleave(2,1);v=v.repeat_interleave(2,1)
        score=(q@k.transpose(-1,-2))*.5
        score=score.masked_fill(torch.ones(T,T,dtype=torch.bool).triu(1),-torch.inf)
        y=torch.softmax(score.float(),-1).half()@v
        merged=y.transpose(1,2).contiguous().reshape(1,T,16)
        x=residual+linear(merged,p+'self_attn.o_proj.weight');residual=x
        n=norm(x,w[p+'post_attention_layernorm.weight'])
        gate=torch.nn.functional.silu(linear(n,p+'mlp.gate_proj.weight'));up=linear(n,p+'mlp.up_proj.weight')
        x=residual+linear(gate*up,p+'mlp.down_proj.weight')
    return torch.nn.functional.linear(norm(x[:,-1:,:],w['model.norm.weight']),w['model.embed_tokens.weight'])[0,0]


class LLMRuntime(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(2);set_threads(2)
    def test_prefill_decode_matches_full(self):
        store=TinyStore();session=QwenSession(store,32)
        session.forward([1,2,3]);stream=session.forward([4]);full=QwenSession(store,32).forward([1,2,3,4])
        torch.testing.assert_close(stream,full,rtol=0,atol=0)
        self.assertEqual(session.length,4)
        for k,v in session.cache:self.assertEqual(tuple(k.shape),(1,2,4,4));self.assertEqual(k.shape,v.shape)
    def test_decode_chunks_match_full(self):
        store=TinyStore();session=QwenSession(store,32);session.forward([1,2]);y=session.forward([3,4])
        torch.testing.assert_close(y,QwenSession(store,32).forward([1,2,3,4]),rtol=0,atol=0)
    def test_independent_pytorch(self):
        store=TinyStore();actual=QwenSession(store,32).forward([1,2,3,4])
        torch.testing.assert_close(actual,torch_reference(store,[1,2,3,4]),atol=.004,rtol=.003)
    def test_eos_and_length_cap(self):
        session=QwenSession(TinyStore(),32);eos=int(session.forward([1,2]).argmax())
        tokens,stopped=session.generate([1,2],4,{eos});self.assertTrue(stopped);self.assertEqual(tokens,[])
        tokens,stopped=session.generate([1,2],3,set());self.assertEqual(len(tokens),3);self.assertFalse(stopped)
    def test_cache_capacity_no_partial_change(self):
        session=QwenSession(TinyStore(),4);session.forward([1,2,3]);old=session.length
        with self.assertRaises(ValueError):session.forward([4,5])
        self.assertEqual(old,session.length)
        session.reset();self.assertEqual(session.length,0);self.assertTrue(all(x is None for x in session.cache))
    def test_weight_alias_shared(self):
        session=QwenSession(TinyStore(),32);self.assertIs(session.embedding,session.head)
    def test_settings_and_relative_paths(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'settings.json';p.write_text(json.dumps({'model_dir':'assets','tokenizer_dir':'tokens','max_new_tokens':4,'max_context':32}),encoding='utf-8')
            cfg=Settings.load(p);self.assertEqual(cfg.model_dir,Path(d)/'assets')
            for key,value in [('threads',0),('max_context',-1),('max_new_tokens',True)]:
                data={'model_dir':'a','tokenizer_dir':'t',key:value};p.write_text(json.dumps(data))
                with self.assertRaises(ValueError):Settings.load(p)
    def test_missing_configuration(self):
        with self.assertRaises(FileNotFoundError):Settings.load(ROOT/'llm/does-not-exist.json')

if __name__=='__main__':unittest.main()
