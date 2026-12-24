"""Joint warehouse policies, sufficient snapshots, independent direct evaluator."""
from __future__ import annotations
import copy
import hashlib
import json
import pickle
import random
import sys
from collections import deque
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE/'vendor'))
from rware.warehouse import Warehouse, RewardType, Direction

CFG = json.loads((HERE/'PROTOCOL.json').read_text())
DELTAS = ((0,-1),(1,0),(0,1),(-1,0))
DIR_INDEX = {Direction.UP:0,Direction.RIGHT:1,Direction.DOWN:2,Direction.LEFT:3}

def seed_of(*values):
    return int.from_bytes(hashlib.sha256(repr(values).encode()).digest()[:8],'little')

def encode(value):
    return json.dumps(value,sort_keys=True,separators=(',',':'),default=int).encode()

def physical(env):
    return (
        tuple((a.id,int(a.x),int(a.y),a.dir.value,
               a.carrying_shelf.id if a.carrying_shelf else 0,bool(a.has_delivered),
               int(a.prev_x) if a.prev_x is not None else -1,
               int(a.prev_y) if a.prev_y is not None else -1,
               a.req_action.value if a.req_action is not None else -1)
              for a in env.agents),
        tuple((s.id,int(s.x),int(s.y)) for s in env.shelfs),
        tuple(s.id for s in env.request_queue), env._cur_steps,
        env._cur_inactive_steps, env.grid.tobytes(),
        encode(env.np_random.bit_generator.state))

def poses(env):
    return tuple((int(a.x),int(a.y)) for a in env.agents)

def assignments(env, candidates, preferred=None):
    available = {s.id:s for s in env.shelfs if s.id in candidates}
    carried = {a.carrying_shelf.id for a in env.agents if a.carrying_shelf}
    used = set(carried); result = {}
    for a in env.agents:
        if a.carrying_shelf: continue
        options = [s for k,s in available.items() if k not in used]
        old = (preferred or {}).get(a.id)
        if old in available and old not in used:
            chosen = available[old]
        elif options:
            chosen = min(options,key=lambda s:(abs(s.x-a.x)+abs(s.y-a.y),s.id))
        else: continue
        used.add(chosen.id); result[a.id] = chosen.id
    return result

def next_cell(env, agent, target, blocked, shuffled=False, rng=None):
    start = (int(agent.x),int(agent.y)); target=tuple(target)
    if start==target: return start
    walls = set()
    if agent.carrying_shelf:
        walls={(int(s.x),int(s.y)) for s in env.shelfs if s.id!=agent.carrying_shelf.id}
    walls |= set(blocked); walls.discard(start)
    if target in walls: return None
    queue = deque([start]); parent = {start:None}
    directions = list(DELTAS)
    if shuffled: rng.shuffle(directions)
    while queue:
        pos=queue.popleft()
        for dx,dy in directions:
            p=(pos[0]+dx,pos[1]+dy)
            if not (0<=p[0]<env.grid_size[1] and 0<=p[1]<env.grid_size[0]): continue
            if p in walls or p in parent: continue
            parent[p]=pos
            if p==target:
                while parent[p]!=start: p=parent[p]
                return p
            queue.append(p)
    return None

@dataclass
class Context:
    env: object
    homes: dict
    initial_requests: tuple
    initial_assignments: dict
    initial_poses: tuple
    recent_poses: list
    stalled: int
    last_delivery: int
    deliveries: float
    fallback_memory: dict
    controller_rng: object

def make_context(layout, seed):
    pars=CFG['layouts'][layout]
    env=Warehouse(**pars,msg_bits=0,sensor_range=1,
        request_queue_size=pars['n_agents'],max_inactivity_steps=None,
        max_steps=CFG['horizon'],reward_type=RewardType.GLOBAL)
    env.reset(seed=seed)
    initial=tuple(s.id for s in env.request_queue)
    return Context(env,{s.id:(int(s.x),int(s.y)) for s in env.shelfs},initial,
        assignments(env,initial),poses(env),[poses(env)],0,0,0.,{},
        random.Random(seed_of(seed,layout,'controller')))

def actions(ctx, mode):
    """Executed controller call. Only sticky controller updates private memory/RNG."""
    env=ctx.env
    requests={s.id for s in env.request_queue}
    if mode=='advice': alloc=ctx.initial_assignments
    else:
        alloc=assignments(env,requests,ctx.fallback_memory if mode=='sticky_random' else None)
        if mode=='sticky_random': ctx.fallback_memory=dict(alloc)
    outputs=[]; reserved=set(); positions=poses(env)
    for a in env.agents:
        here=(int(a.x),int(a.y)); carrying=a.carrying_shelf
        if carrying:
            target = min(env.goals,key=lambda p:(abs(p[0]-a.x)+abs(p[1]-a.y),p)) if carrying.id in requests else ctx.homes[carrying.id]
            if here==tuple(target) and carrying.id not in requests:
                outputs.append(4); reserved.add(here); continue
        else:
            sid=alloc.get(a.id)
            if sid is None: outputs.append(0); reserved.add(here); continue
            shelf=env.shelfs[sid-1]; target=(int(shelf.x),int(shelf.y))
            if any(other.carrying_shelf and other.carrying_shelf.id==sid for other in env.agents):
                outputs.append(0); reserved.add(here); continue
            if here==target: outputs.append(4); reserved.add(here); continue
        blocking=set()
        if mode in ('reservation','sticky_random'):
            blocking=set(positions)-{here}; blocking|=reserved
        nxt=next_cell(env,a,target,blocking,mode=='sticky_random',ctx.controller_rng)
        if nxt is None or nxt==here:
            outputs.append(0); reserved.add(here); continue
        delta=(nxt[0]-here[0],nxt[1]-here[1]); desired=DELTAS.index(delta)
        cur=DIR_INDEX[a.dir]; turn=(desired-cur)%4
        action=1 if turn==0 else (2 if turn==3 else 3)
        outputs.append(action); reserved.add(nxt if action==1 else here)
    return outputs

def features(ctx):
    env=ctx.env; current=tuple(s.id for s in env.request_queue)
    proposals=actions(ctx,'advice')  # pure: no private RNG/memory updates
    destinations=[]
    for a,act in zip(env.agents,proposals):
        dx,dy=DELTAS[DIR_INDEX[a.dir]]
        destinations.append((int(a.x+dx),int(a.y+dy)) if act==1 else (int(a.x),int(a.y)))
    occupied=set(poses(env))
    congestion=len(set(destinations))<len(destinations) or any(
        act==1 and dst in occupied for act,dst in zip(proposals,destinations))
    new_alloc=assignments(env,set(current))
    return dict(t=env._cur_steps,request_change=set(current)!=set(ctx.initial_requests),
        stalled3=ctx.stalled>=3,no_delivery15=env._cur_steps-ctx.last_delivery>=15,
        congestion=congestion,
        load_stale=any(a.carrying_shelf and a.carrying_shelf.id not in current for a in env.agents),
        allocation_change=any(new_alloc.get(a.id)!=ctx.initial_assignments.get(a.id)
                              for a in env.agents if not a.carrying_shelf),
        radius4=any(abs(p[0]-q[0])+abs(p[1]-q[1])>=4 for p,q in zip(poses(env),ctx.initial_poses)),
        route_blocked=any(act==0 and not a.carrying_shelf and a.id in ctx.initial_assignments
                          for a,act in zip(env.agents,proposals)))

def fires(gate, f):
    if '@' in gate:
        event, minimum_age = gate.split('@')
        return bool(f[event]) and f['t'] >= int(minimum_age)
    if gate=='accept': return False
    if gate=='reject': return True
    if gate.startswith('age'): return f['t']>=int(gate[3:])
    if gate.startswith('time'): return f['t']>=int(gate[4:])
    return bool(f[gate])

def advance(ctx,mode):
    before=poses(ctx.env)
    act=actions(ctx,mode)
    _,rewards,terminated,truncated,_=ctx.env.step(act)
    reward=float(sum(rewards)/len(rewards))
    after=poses(ctx.env)
    # Whole-fleet immobility includes turning; this is a frozen heuristic, not a collision detector.
    ctx.stalled=ctx.stalled+1 if after==before else 0
    ctx.recent_poses=(ctx.recent_poses+[after])[-4:]
    if reward: ctx.last_delivery=ctx.env._cur_steps
    ctx.deliveries+=reward
    token=(physical(ctx.env),tuple(act),tuple(float(r) for r in rewards),bool(terminated),
           bool(truncated),mode,tuple(sorted(ctx.fallback_memory.items())),
           ctx.controller_rng.getstate(),ctx.stalled,ctx.last_delivery)
    return token, bool(terminated or truncated)

def direct(initial,gate,fallback):
    """Independent online loop: no backbone, no cached first-rejection times."""
    ctx=pickle.loads(pickle.dumps(initial,protocol=5)); trace=[]; latched=False; first=None
    while ctx.env._cur_steps<CFG['horizon']:
        if not latched and fires(gate,features(ctx)):
            latched=True; first=ctx.env._cur_steps
        token,done=advance(ctx,fallback if latched else 'advice'); trace.append(token)
        if done: break
    return ctx.deliveries,tuple(trace),first

def continuation(snapshot,fallback):
    ctx=pickle.loads(snapshot); trace=[]
    while ctx.env._cur_steps<CFG['horizon']:
        token,done=advance(ctx,fallback); trace.append(token)
        if done: break
    return ctx.deliveries,tuple(trace)

def evaluate(initial,gates,method):
    fallbacks=CFG['fallbacks']; values={}; traces={}; policy_steps={}
    first={}; transitions=calls=0; snapshot_bytes=0
    if method=='direct':
        for gate in gates:
            for fallback in fallbacks:
                value,trace,t=direct(initial,gate,fallback)
                key=gate+'|'+fallback; values[key]=value; traces[key]=trace
                policy_steps[key]=len(trace); first[gate]=t
                transitions+=len(trace); calls+=1
        return dict(values=values,traces=traces,transitions=transitions,calls=calls,
                    first=first,snapshot_bytes=0,policy_steps=policy_steps)
    ctx=pickle.loads(pickle.dumps(initial,protocol=5)); raw=[]; snapshots={}
    while ctx.env._cur_steps<CFG['horizon']:
        t=ctx.env._cur_steps; feat=features(ctx)
        new=[g for g in gates if g not in first and fires(g,feat)]
        if new:
            snap=pickle.dumps(ctx,protocol=5); snapshots[t]=snap; snapshot_bytes+=len(snap)
            for g in new: first[g]=t
        token,done=advance(ctx,'advice'); raw.append(token)
        if done: break
    raw=tuple(raw); transitions=len(raw); cache={}
    if method=='frtc':
        for t,snap in snapshots.items():
            for fallback in fallbacks:
                out=continuation(snap,fallback); cache[(t,fallback)]=out
                calls+=1; transitions+=len(out[1])
    for gate in gates:
        t=first.get(gate)
        for fallback in fallbacks:
            key=gate+'|'+fallback
            if t is None: values[key]=ctx.deliveries; traces[key]=raw
            else:
                if method=='frtc': value,suffix=cache[(t,fallback)]
                elif method=='snapshot_memo_prekey':
                    memo_key=(snapshots[t],fallback)
                    if memo_key not in cache:
                        cache[memo_key]=continuation(snapshots[t],fallback)
                        calls+=1; transitions+=len(cache[memo_key][1])
                    value,suffix=cache[memo_key]
                else:
                    value,suffix=continuation(snapshots[t],fallback)
                    calls+=1; transitions+=len(suffix)
                values[key]=value; traces[key]=raw[:t]+suffix
            policy_steps[key]=len(traces[key])
    return dict(values=values,traces=traces,transitions=transitions,calls=calls,
                first={g:first.get(g) for g in gates},snapshot_bytes=snapshot_bytes,
                policy_steps=policy_steps)
