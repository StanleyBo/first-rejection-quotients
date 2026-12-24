"""Native Pendulum, exported learned Gaussian actors, exact restoration."""
import copy
from dataclasses import dataclass
import json
import math
from pathlib import Path
import pickle
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent/'vendor'))
import gymnasium as gym

ROOT=Path(__file__).resolve().parent
CFG=json.loads((ROOT/'PROTOCOL.json').read_text())
H=200
POLICIES=sorted(g+'|'+f for g in CFG['gates'] for f in CFG['fallbacks'])
MODELS={}

def actor(obs,name):
    if name not in MODELS:
        with np.load(ROOT/'models'/f'{name}.npz') as z:MODELS[name]={k:z[k].copy() for k in z.files}
    m=MODELS[name];x=obs
    for i in range(3):
        x=m[f'w{i}']@x+m[f'b{i}']
        if i<2:x=np.tanh(x)
    return x,np.exp(m['log_std'])

@dataclass
class Context:
    env: object
    obs: object
    rng: object
    steps: int=0
    total: float=0.0

def initial(seed):
    env=gym.make('Pendulum-v1')
    obs,_=env.reset(seed=int(seed))
    return Context(env,obs,np.random.default_rng(np.random.SeedSequence([int(seed),934])))

def fires(g,ctx):
    if g=='accept':return False
    if g=='reject':return True
    if g.startswith('age'):return ctx.steps>=int(g[3:])
    co,si,vel=ctx.obs;v=abs(float(vel));a=abs(math.atan2(float(si),float(co)))
    return {'angle05':a>=.5,'angle15':a>=1.5,'speed2':v>=2,'speed5':v>=5,
            'unstable':co<.5 and v>2,'upright':co>=.95,'settled':co>=.95 and v<1}[g]

class Exhausted(Exception):pass

@dataclass
class Budget:
    limit: int
    spent: int=0
    def charge(self):
        if self.spent>=self.limit:raise Exhausted()
        self.spent+=1

def rng_token(rng):
    s=rng.bit_generator.state
    return (s['state']['state'],s['state']['inc'],s['has_uint32'],s['uinteger'])

def advance(ctx,mode,budget=None,trace=True):
    if budget is not None:budget.charge()
    mean,std=actor(ctx.obs,mode)
    action=np.clip(mean+std*ctx.rng.standard_normal(size=1),-2.,2.).astype(np.float32)
    obs,reward,terminated,truncated,_=ctx.env.step(action)
    ctx.obs=obs;ctx.steps+=1;ctx.total+=float(reward)
    if not trace:return None
    return (tuple(float(x) for x in obs),tuple(float(x) for x in ctx.env.unwrapped.state),
            float(action[0]),float(reward),bool(terminated),bool(truncated),mode,
            ctx.steps,ctx.total,rng_token(ctx.rng),rng_token(ctx.env.unwrapped.np_random),
            float(ctx.env.unwrapped.last_u))

def direct(start,gate,fallback,budget=None,trace=True):
    ctx=pickle.loads(pickle.dumps(start,protocol=5));first=None;tokens=[]
    while ctx.steps<H:
        if first is None and fires(gate,ctx):first=ctx.steps
        token=advance(ctx,fallback if first is not None else 'advice',budget,trace)
        if trace:tokens.append(token)
    return ctx.total,tuple(tokens),first

def backbone(start,gates,budget=None,trace=True):
    ctx=pickle.loads(pickle.dumps(start,protocol=5));first={};snaps={};tokens=[]
    while ctx.steps<H:
        new=[g for g in gates if g not in first and fires(g,ctx)]
        if new:
            t=ctx.steps;snaps[t]=pickle.dumps(ctx,protocol=5)
            for g in new:first[g]=t
        token=advance(ctx,'advice',budget,trace)
        if trace:tokens.append(token)
    return ctx.total,tuple(tokens),{g:first.get(g) for g in gates},snaps

def suffix(snap,mode,budget=None,trace=True):
    ctx=pickle.loads(snap);tokens=[]
    while ctx.steps<H:
        token=advance(ctx,mode,budget,trace)
        if trace:tokens.append(token)
    return ctx.total,tuple(tokens)

def evaluate(seed,method,start=None):
    if start is None:start=initial(seed)
    values={};traces={};first={};steps=0;calls=0;snapbytes=0
    if method=='direct':
        for p in POLICIES:
            g,f=p.split('|');value,trace,t=direct(start,g,f)
            values[p]=value;traces[p]=trace;first[g]=t;steps+=len(trace);calls+=1
    else:
        raw,rawtrace,first,snaps=backbone(start,CFG['gates'])
        steps=H;snapbytes=sum(len(s) for s in snaps.values());cache={}
        for p in POLICIES:
            g,f=p.split('|');t=first[g]
            if t is None:values[p]=raw;traces[p]=rawtrace
            else:
                key=(t,f) if method=='frtc' else (snaps[t],f)
                if key not in cache:
                    cache[key]=suffix(snaps[t],f);steps+=H-t;calls+=1
                value,tail=cache[key];values[p]=value;traces[p]=rawtrace[:t]+tail
    start.env.close()
    return dict(values=values,traces=traces,first=first,transitions=steps,calls=calls,snapshot_bytes=snapbytes)

def live_row(seed,active,method,budget,order):
    """Budget-stopped execution exposes a value only after its rollout completes."""
    start=initial(seed);available={}
    try:
        if method=='direct':
            for p in order:
                if p not in active:continue
                g,f=p.split('|');value,_,_=direct(start,g,f,budget,trace=False)
                available[p]=value
        else:
            gates=sorted({p.split('|')[0] for p in active})
            raw,_,first,snaps=backbone(start,gates,budget,trace=False);cache={}
            for p in order:
                if p in active and first[p.split('|')[0]] is None:available[p]=raw
            for p in order:
                if p not in active or p in available:continue
                g,f=p.split('|');t=first[g]
                if t is None:available[p]=raw;continue
                key=(t,f) if method=='frtc' else (snaps[t],f)
                if key not in cache:cache[key]=suffix(snaps[t],f,budget,trace=False)[0]
                for q in order:
                    qg,qf=q.split('|')
                    if q in active and first[qg]==t and qf==f:available[q]=cache[key]
    except Exhausted:
        pass
    finally:start.env.close()
    return available
