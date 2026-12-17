import ast
import importlib.util
import logging
from pathlib import Path
import re

import numpy as np
import pytest

from causalcache.baselines.bac import acs_steps, apply_bua, trace_arrays

REF = Path(__file__).resolve().parents[1]/'src/causalcache/baselines/bac_reference'


def reference_scheduler():
    spec = importlib.util.spec_from_file_location('bac_official_scheduler', REF/'optimal_cache_scheduler.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.OptimalCacheScheduler


@pytest.mark.parametrize('seed', range(5))
def test_acs_official_parity(seed):
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(10,20))
    a /= np.linalg.norm(a, axis=1, keepdims=True)
    similarity = a@a.T
    cls = reference_scheduler()
    for updates in range(1,11):
        assert acs_steps(similarity,updates) == cls(similarity_matrix=similarity).compute_optimal_steps(updates)


def test_acs_ties():
    for updates in range(1,11):
        assert acs_steps(np.ones((10,10)),updates) == reference_scheduler()(similarity_matrix=np.ones((10,10))).compute_optimal_steps(updates)


@pytest.mark.parametrize('top_n', [0,1,3,6,90])
def test_bua_official_parity(top_n):
    rng = np.random.default_rng(71)
    refresh = rng.random((10,30,3)) > .8
    refresh[0] = True
    error = rng.random((30,3))
    out,selected = apply_bua(refresh,error,top_n)
    names = [f'decoder.layers.{l}_{k}' for l in range(30) for k in ('sa_block','mha_block','ff_block')]
    steps = {name:np.flatnonzero(refresh[:,i//3,i%3]).tolist() for i,name in enumerate(names)}
    tree = ast.parse((REF/'diffusion_cache_wrapper.py').read_text())
    node = next(n for n in ast.walk(tree) if isinstance(n,ast.If) and ast.unparse(n.test)=='len(bu_blocks) > 1')
    scope = dict(re=re, logger=logging.getLogger('test'), bu_blocks=[names[i] for i in selected], block_steps=steps)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[node],type_ignores=[])),'reference_bua','exec'),scope)
    for i,name in enumerate(names):
        assert np.flatnonzero(out[:,i//3,i%3]).tolist() == steps[name]
    assert np.all(out | ~refresh)


def test_trace_coverage():
    rows = [(s,l,k,p,0.5,0.1) for s in range(10) for l in range(30) for k in range(3) for p in range(s)]
    similarity,errors = trace_arrays(rows)
    assert similarity.shape == (30,3,10,10)
    np.testing.assert_allclose(errors,.1)
    with pytest.raises(ValueError):
        trace_arrays(rows[:-1])
    with pytest.raises(ValueError):
        trace_arrays(rows+[rows[0]])


def test_runtime_full_equivalence_and_cache_sources(monkeypatch):
    import torch
    from fastwam.models.wan22 import mot,wan_video_dit
    from causalcache.baselines.bac import install_bac
    torch.set_num_threads(1)
    torch.manual_seed(19)
    def attention(q,k,v,num_heads,ctx_mask=None):
        assert num_heads==1
        return torch.nn.functional.scaled_dot_product_attention(q[:,None],k[:,None],v[:,None],attn_mask=ctx_mask)[:,0]
    monkeypatch.setattr(mot,'flash_attention',attention)
    monkeypatch.setattr(wan_video_dit,'flash_attention',attention)
    def expert():
        m = torch.nn.Module()
        m.blocks = torch.nn.ModuleList([wan_video_dit.DiTBlock(4,4,1,8) for _ in range(30)])
        m.num_heads,m.attn_head_dim = 1,4
        return m
    model = mot.MoT(dict(action=expert(),video=expert()),False).eval()
    kwargs = dict(action_tokens=torch.randn(1,2,4),action_freqs=torch.ones(2,1,2,dtype=torch.complex128),
        action_t_mod=torch.randn(1,6,4),action_context_payload=dict(context=torch.randn(1,3,4)),
        video_kv_cache=[dict(k=torch.randn(1,1,4),v=torch.randn(1,1,4)) for _ in range(30)],
        attention_mask=torch.ones(3,3,dtype=torch.bool),video_seq_len=1)
    with torch.no_grad():
        reference = model.forward_action_with_video_cache(**kwargs)
        full = np.ones((10,30,3),bool)
        with install_bac(full):
            output = model.forward_action_with_video_cache(**kwargs,residual_cache_enabled=True,
                residual_cache_step_idx=0,residual_cache_state={})
        torch.testing.assert_close(reference,output,rtol=0,atol=0)
        schedule = np.zeros_like(full)
        schedule[0] = True
        schedule[4,:,2] = True
        calls = [0,0,0]
        handles = []
        for block in model.mixtures['action'].blocks:
            for k,module in enumerate((block.self_attn.o,block.cross_attn,block.ffn)):
                def count(_m,_a,_o,k=k):
                    calls[k]+=1
                handles.append(module.register_forward_hook(count))
        state = {}
        with install_bac(schedule):
            first = model.forward_action_with_video_cache(**kwargs,residual_cache_enabled=True,
                residual_cache_step_idx=0,residual_cache_state=state)
            for step in range(1,10):
                output = model.forward_action_with_video_cache(**kwargs,residual_cache_enabled=True,
                    residual_cache_step_idx=step,residual_cache_state=state)
                if step<4:
                    torch.testing.assert_close(first,output,rtol=0,atol=0)
            with pytest.raises(ValueError,match='sequence'):
                model.forward_action_with_video_cache(**kwargs,residual_cache_enabled=True,
                    residual_cache_step_idx=9,residual_cache_state=state)
        for h in handles:
            h.remove()
        assert calls==[30,30,60]
        assert state['stats']['bac_cached_submodules']==780


def test_eval_wrapper_targets_child(monkeypatch, tmp_path):
    from causalcache.baselines import run as entry
    import sys
    spec = tmp_path/'uniform.json'
    spec.write_text('{"method": "uniform", "interval": 3, "nfe": 10}')
    commands = []
    monkeypatch.setattr(entry.subprocess,'Popen',lambda cmd,*a,**k:commands.append(cmd))
    monkeypatch.setattr(sys,'argv',['entry',str(spec),'eval.py','gpu_id=0'])
    monkeypatch.setattr(sys,'path',list(sys.path))
    def run(script,run_name):
        assert script=='eval.py'
        assert 'EVALUATION.residual_cache_enabled=true' in sys.argv
        entry.subprocess.Popen(['python','-u','script/eval_policy.py','--config','test'])
    monkeypatch.setattr(entry.runpy,'run_path',run)
    entry.main()
    assert commands[0][3:6]==['--child',str(spec),'script/eval_policy.py']
