"""Native recurrent local controllers with privately retained task commitments."""
from dataclasses import dataclass
import hashlib,itertools,json,pickle
from env_api import ROOT,np,make,observations,actions
from actors import step
CFG=json.loads((ROOT/'PROTOCOL.json').read_text());REC=CFG['recovery']
MODES=['advice']+[f'bc{s}' for s in REC['seeds']];FALLBACKS=MODES[1:];WEIGHTS={}

def weights(mode):
    if mode not in WEIGHTS:
        with np.load(ROOT/'models'/f'{mode}.npz') as z:WEIGHTS[mode]={k:z[k].copy() for k in z.files}
    return WEIGHTS[mode]

def assignments(obs):
    pos=obs[:,2:4];land=obs[0,4:10].reshape(3,2)+pos[0]
    return sorted(itertools.permutations(range(3)),key=lambda p:(sum(float(np.linalg.norm(pos[i]-land[p[i]])) for i in range(3)),p))

def policy_inputs(obs,goals):
    rel=np.stack([obs[i,4+2*int(goals[i]):6+2*int(goals[i])] for i in range(3)])
    return np.concatenate([obs,rel],axis=1).astype(np.float32)

def chain(env):
    while True:
        yield env
        if 'aec_env' in vars(env):env=vars(env)['aec_env']
        elif 'env' in vars(env):env=vars(env)['env']
        else:break

def env_state(env):
    return [{k:v for k,v in vars(e).items() if k not in ('env','aec_env','screen','game_font','viewer')} for e in chain(env)]

def restore_env(states,H):
    env=make(H)
    for e,s in zip(chain(env),states):
        links={k:v for k,v in vars(e).items() if k in ('env','aec_env','screen','game_font','viewer')};vars(e).clear();vars(e).update(s);vars(e).update(links)
    return env

@dataclass
class Context:
    env:object
    obs:object
    hidden:object
    goals:object
    rngs:object
    horizon:int=100
    t:int=0
    total:float=0.

def initial(seed):
    env=make(100);obs=observations(env.reset(seed=seed)[0]);goals=np.array(assignments(obs)[:3],int)
    return Context(env,obs,np.zeros((4,3,32),np.float32),goals,[np.random.default_rng(np.random.SeedSequence([seed,947,i])) for i in range(3)])

def snapshot(c):return pickle.dumps((env_state(c.env),c.obs,c.hidden,c.goals,c.rngs,c.horizon,c.t,c.total),protocol=5)
def restore(s):
    states,o,h,g,r,H,t,total=pickle.loads(s);return Context(restore_env(states,H),o,h,g,r,H,t,total)

def advance(c,mode,latched=False,trace=False):
    idx=MODES.index(mode);active=[idx] if latched else range(4);chosen=None
    for j in active:
        x=c.obs if j==0 else policy_inputs(c.obs,c.goals[j-1]);lo,c.hidden[j]=step(x,c.hidden[j],weights(MODES[j]))
        if j==idx:chosen=lo if j==0 else lo/REC['evaluation_temperature']
    prob=np.exp(chosen-chosen.max(axis=1,keepdims=True));prob/=prob.sum(axis=1,keepdims=True)
    a=[min(4,int(np.searchsorted(np.cumsum(prob[i]),c.rngs[i].random(),side='right'))) for i in range(3)]
    ob,r,term,trunc,_=c.env.step(actions(a));c.obs=observations(ob);c.t+=1;rewards=tuple(float(r[f'agent_{i}']) for i in range(3));c.total+=sum(rewards)/3
    if trace:
        w=list(chain(c.env))[-1].world;physical=tuple((tuple(x.state.p_pos),tuple(x.state.p_vel)) for x in w.agents+w.landmarks)
        # Environmental trace, plus the active controller state. Inactive hidden
        # states after latching are irrelevant and intentionally not advanced.
        return (c.obs.tobytes(),tuple(a),rewards,tuple(term.values()),tuple(trunc.values()),physical,c.hidden[idx].tobytes(),tuple(c.goals[idx-1]) if idx else None,tuple(repr(x.bit_generator.state) for x in c.rngs),mode,c.t,c.total)

def checkpoint(seed):
    c=initial(seed)
    for _ in range(10):advance(c,'advice')
    s=snapshot(c);c.env.close();return s

def suffix(s,mode,phase=None,draw=None,omission=None,trace=False):
    c=restore(s)
    if phase is not None:
        # phase[0] is independent context identity, phase[1] is the experiment
        # tape namespace. Complete decision state is retained when resampling.
        seed,stream=phase;c.rngs=[np.random.default_rng(np.random.SeedSequence([seed,948,stream,draw,i])) for i in range(3)]
    if omission=='agent0_commitment':c.goals[:,0]=0
    elif omission=='agent0_gru':c.hidden[:,0]=0
    tr=[]
    while c.t<c.horizon:
        token=advance(c,mode,latched=True,trace=trace)
        if trace:tr.append(token)
    val=c.total;c.env.close();return (val,tuple(tr)) if trace else val

def choose(scores):return min(scores,key=lambda b:(-scores[b],b))

def exact_test(seed):
    gates=[None,0,5,10,20];s=checkpoint(seed) # also checks restoration from nonzero time
    # A separate initial snapshot is used for the policy library check.
    c=initial(seed);start=snapshot(c);c.env.close();direct={}
    for t in gates:
        for b in FALLBACKS:
            c=restore(start);tr=[]
            while c.t<100:tr.append(advance(c,'advice' if t is None or c.t<t else b,latched=t is not None and c.t>=t,trace=True))
            direct[(t,b)]=(c.total,tuple(tr));c.env.close()
    c=restore(start);snaps={};back=[]
    while c.t<100:
        if c.t in [0,5,10,20]:snaps[c.t]=snapshot(c)
        back.append(advance(c,'advice',trace=True))
    raw=c.total;c.env.close();counts=[]
    for method,reverse in [('frtc',False),('memo',False),('frtc',True)]:
        cache={};calls=0;transitions=100
        pp=list(direct);pp=pp[::-1] if reverse else pp
        for t,b in pp:
            if t is None:value=(raw,tuple(back))
            else:
                key=(t,b) if method=='frtc' else (snaps[t],b)
                if key not in cache:cache[key]=suffix(snaps[t],b,trace=True);calls+=1;transitions+=100-t
                val,tr=cache[key];value=(val,tuple(back[:t])+tr)
            assert value==direct[(t,b)],(seed,method,t,b)
        counts.append({'method':method,'reverse':reverse,'suffix_calls':calls,'transitions':transitions})
    return {'comparisons':len(direct)*3,'counts':counts,'direct_digest':hashlib.sha256(repr(direct).encode()).hexdigest()}
