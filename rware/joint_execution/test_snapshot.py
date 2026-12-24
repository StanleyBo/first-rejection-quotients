"""Adversarial sufficiency tests, on seeds outside all experimental blocks."""
import hashlib
import json
import pickle
import random
from pathlib import Path
import numpy as np
import warehouse_core as w

ROOT=Path(__file__).resolve().parent

def clone(ctx): return pickle.loads(pickle.dumps(ctx,protocol=5))
def visible_key(ctx): return w.physical(ctx.env)[:-1]

def main():
    findings={}; checked=0
    for layout in w.CFG['layouts']:
        for seed in range(20940001,20940005):
            ctx=w.make_context(layout,seed)
            for _ in range(12): w.advance(ctx,'sticky_random')
            saved=pickle.dumps(ctx,protocol=5)
            for fallback in w.CFG['fallbacks']:
                a=w.continuation(saved,fallback); b=w.continuation(saved,fallback)
                assert a==b
                checked+=1
            # Gate order and gate passivity are checked on the original finite library.
            for lib,gates in w.CFG['libraries'].items():
                initial=w.make_context(layout,seed)
                forward=w.evaluate(initial,gates,'snapshot_memo_prekey')
                reverse=w.evaluate(initial,list(reversed(gates)),'frtc')
                assert forward['values']==reverse['values']
                assert forward['traces']==reverse['traces']
            # Find a native delivery transition whose request replacement needs RNG.
            state=w.make_context(layout,seed)
            for step in range(w.CFG['horizon']):
                before=clone(state)
                token,done=w.advance(state,'dynamic_greedy')
                if state.deliveries>before.deliveries and 'environment_rng' not in findings:
                    altered=clone(before)
                    altered.env.np_random.bit_generator.state=np.random.default_rng(seed+1000).bit_generator.state
                    assert visible_key(before)==visible_key(altered)
                    a=clone(before); ta,_=w.advance(a,'dynamic_greedy')
                    tb,_=w.advance(altered,'dynamic_greedy')
                    if ta[0][2]!=tb[0][2]:
                        findings['environment_rng']=dict(layout=layout,seed=seed,time=step,
                            same_visible_key=True,original_requests=list(ta[0][2]),
                            altered_requests=list(tb[0][2]),
                            explanation='Same physical checkpoint, different RNG -> different native replacement request.')
                if done: break
            initial=w.make_context(layout,seed)
            requests=[s.id for s in initial.env.request_queue]
            if len(requests)>=2 and 'controller_memory' not in findings:
                a=clone(initial); b=clone(initial)
                a.fallback_memory={agent.id:requests[j%len(requests)] for j,agent in enumerate(a.env.agents)}
                b.fallback_memory={agent.id:requests[(j+1)%len(requests)] for j,agent in enumerate(b.env.agents)}
                assert visible_key(a)==visible_key(b)
                aa=w.actions(a,'sticky_random'); bb=w.actions(b,'sticky_random')
                if aa!=bb:
                    findings['controller_memory']=dict(layout=layout,seed=seed,
                        same_visible_key=True,actions_a=aa,actions_b=bb,
                        explanation='Same physical checkpoint/RNG, different sticky task memory -> different actions.')
    assert 'environment_rng' in findings and 'controller_memory' in findings, findings
    result=dict(restoration_cases=checked,gate_enumeration_invariant=True,
        hidden_state_counterexamples=findings,
        claim='Executable counterexamples to incomplete keys; not a new key-minimality theorem.',
        test_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (ROOT/'results/SNAPSHOT_TESTS.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))

if __name__=='__main__': main()
