"""BAC ACS + BUA on the three residual branches of a FastWAM action block."""
from contextlib import contextmanager
import inspect
import numpy as np
import torch

KINDS = ('mixed_attention', 'text_cross_attention', 'ffn')


def acs_steps(similarity, updates):
    n = len(similarity)
    if similarity.shape != (n,n) or not np.isfinite(similarity).all() or not 1<=updates<=n:
        raise ValueError('invalid ACS similarity/update count')
    cost = np.zeros((n,n))
    for a in range(n):
        for b in range(a,n):
            cost[a,b] = similarity[a,a:b+1].sum()
    dp = np.full((updates+1,n),-np.inf)
    path = np.zeros((updates+1,n),int)
    dp[1] = cost[0]
    for k in range(2,updates+1):
        for i in range(k-1,n):
            js = list(range(k-2,i))
            vals = [dp[k-1,j]+cost[j+1,i] for j in js]
            j = js[int(np.argmax(vals))]
            dp[k,i],path[k,i] = max(vals),j
    steps=[]
    k,i=updates,n-1
    while k>1:
        j=path[k,i]
        steps.append(j+1)
        k,i=k-1,j
    return sorted([0,*steps])


def apply_bua(refresh, errors, top_n=3):
    out = np.asarray(refresh,bool).copy()
    if out.ndim!=3 or out.shape[2]!=3 or errors.shape!=out.shape[1:]:
        raise ValueError('invalid BUA shape')
    selected = sorted(range(errors.size),key=lambda i:(-errors.flat[i],i))[:top_n]
    # Official implementation processes selected blocks in increasing layer/type order.
    if len(selected)>1:
        for index in sorted(selected):
            layer,kind=divmod(index,3)
            out[:,layer,kind] |= out[:,layer:,2].any(axis=1)
    return out,selected


@contextmanager
def install_bac(refresh, capture=False):
    from fastwam.models.wan22.mot import MoT
    from fastwam.models.wan22.wan_video_dit import modulate
    refresh=np.asarray(refresh,bool)
    if refresh.shape!=(10,30,3) or not refresh[0].all():
        raise ValueError('BAC schedule must be 10x30x3 and refresh S1')
    original=MoT.forward_action_with_video_cache
    signature=inspect.signature(original)
    records=[]
    cache={}
    history={}
    chunk={'next':0,'rows':[]}

    def forward(self,*args,**kwargs):
        b=signature.bind(self,*args,**kwargs)
        b.apply_defaults()
        q=b.arguments
        s=q['residual_cache_step_idx']
        if s is None or not 0<=s<10 or not q['residual_cache_enabled']:
            raise ValueError('BAC requires explicit ten-step residual-enabled inference')
        if s==0:
            cache.clear(); history.clear(); chunk['next']=0; chunk['rows']=[]
        if s!=chunk['next']:
            raise ValueError('BAC step sequence mismatch')
        chunk['next']+=1
        if self.training or q['active_layers'] is not None or q['kv_agg_layers'] or q['layer_gates'] is not None or q['cross_attn_every_n_layers']!=1:
            raise ValueError('unsupported BAC mixed execution mode')
        context=q['action_context_payload']
        if context is None or context.get('context') is None:
            raise ValueError('BAC requires text-cross-attention context')
        mask=context.get('mask')
        if mask is not None and mask.dim()==3:
            mask=mask.unsqueeze(1)
        x=q['action_tokens']
        sv=q['video_seq_len']
        amask=q['attention_mask'][sv:sv+x.shape[1],:sv+x.shape[1]]
        expert=self.mixtures['action']
        if len(expert.blocks)!=30 or len(q['video_kv_cache'])!=30:
            raise ValueError('BAC layer count mismatch')
        for l,block in enumerate(expert.blocks):
            shift,scale,gate,shift_mlp,scale_mlp,gate_mlp=self._split_modulation(block,q['action_t_mod'])
            def branch(kind,compute):
                key=(l,kind)
                if refresh[s,l,kind]:
                    residual=compute()
                    cache[key]=residual.detach()
                else:
                    if key not in cache:
                        raise ValueError('BAC attempted reuse without source')
                    residual=cache[key]
                if capture:
                    f=residual.detach().reshape(-1).float()
                    h=history.setdefault(key,[])
                    for prev,g in enumerate(h):
                        cos=torch.nn.functional.cosine_similarity(f[None],g[None]).item()
                        mae=(f-g).abs().mean().item()
                        chunk['rows'].append((s,l,kind,prev,cos,mae))
                    h.append(f.clone())
                return residual
            def mixed():
                qa,ka,va,_,g,_,_,_,_=self._build_expert_attention_io(
                    expert,block,x,q['action_freqs'],q['action_t_mod'])
                video=q['video_kv_cache'][l]
                out=self._mixed_attention(qa,torch.cat([video['k'],ka],1),torch.cat([video['v'],va],1),amask)
                return g*block.self_attn.o(out)
            x=x+branch(0,mixed)
            x=x+branch(1,lambda:block.cross_attn(block.norm3(x),context['context'],ctx_mask=mask))
            x=x+branch(2,lambda:gate_mlp*block.ffn(modulate(block.norm2(x),shift_mlp,scale_mlp)))
        state=q['residual_cache_state']
        if state is None:
            raise ValueError('missing BAC chunk state')
        stats=state.setdefault('stats',dict(num_real_blocks=0,num_cached_blocks=0,
            num_skipped_blocks=0,num_fallback_blocks=0,steps=[],
            policy='bac_submodule',whole_layer_counter_semantics='visited layers, not submodule compute',
            bac_real_submodules=0,bac_cached_submodules=0,bac_refresh=[]))
        stats['num_real_blocks']+=30
        stats['steps'].append(dict(step_idx=s,real_layers=list(range(30)),cached_layers=[]))
        stats['bac_real_submodules']+=int(refresh[s].sum())
        stats['bac_cached_submodules']+=int((~refresh[s]).sum())
        stats['bac_refresh'].append(refresh[s].astype(int).tolist())
        if s==9 and capture:
            records.append(list(chunk['rows']))
        return x
    MoT.forward_action_with_video_cache=forward
    try:
        yield records
    finally:
        MoT.forward_action_with_video_cache=original


def trace_arrays(rows):
    similarity=np.broadcast_to(np.eye(10),(30,3,10,10)).copy()
    l1=np.zeros_like(similarity)
    seen=set()
    for s,l,k,p,cos,mae in rows:
        if not 0<=p<s<10 or not 0<=l<30 or not 0<=k<3 or (s,l,k,p) in seen:
            raise ValueError('invalid BAC trace indices')
        if not np.isfinite([cos,mae]).all() or not -1.000001<=cos<=1.000001 or mae<0:
            raise ValueError('invalid BAC trace values')
        seen.add((s,l,k,p))
        similarity[l,k,s,p]=similarity[l,k,p,s]=cos
        l1[l,k,s,p]=l1[l,k,p,s]=mae
    if len(seen)!=4050:
        raise ValueError('missing BAC source pairs')
    errors=l1[:,:,np.tril_indices(10,-1)[0],np.tril_indices(10,-1)[1]].mean(-1)
    return similarity,errors
