"""Save periodic Racetrack states, replay advice to the exact rejection step."""
import csv,random,time,tracemalloc
from racetrack import bench, OUT
c=bench.c

def reconstruct(data,seed,horizon,stride):
    tr,stale,plan,fresh,_=data
    gates=c.gate_specs(c.protocol())
    fallbacks=c.protocol()['library']['fallbacks']
    rng=random.Random(c.seed_of(seed,'execution'))
    state=tr.start;cost=0.;coll=0;t=0
    anchors={};first={};actions=[];replay=0;work=0;restore_ns=0;save_ns=0
    while t<horizon and not tr.goal(state):
        if t%stride==0:
            start=time.perf_counter_ns()
            anchors[t]=c.Snapshot(state,t,cost,coll,rng.getstate())
            save_ns+=time.perf_counter_ns()-start
        a=c.raw_action(stale,plan,state);features=c.features(tr,stale,plan,state,a)
        for g in gates:
            if g['id'] not in first and c.gate_fires(g,t,*features):first[g['id']]=t
        actions.append(a);state,delta=tr.sample(state,a,rng);cost+=delta;coll+=int(delta>1);t+=1
    final=c.finish(tr,state,cost)
    raw=(c.normalized_utility(final,tr,horizon),final,int(tr.goal(state)),coll,tuple(actions))
    suffix={}
    for j in sorted(set(first.values())):
        start=time.perf_counter_ns()
        anchor=anchors[j//stride*stride];state,tc,nc=anchor.state,anchor.cost,anchor.collisions
        rng.setstate(anchor.rng_state)
        for k in range(anchor.t,j):
            state,d=tr.sample(state,actions[k],rng);tc+=d;nc+=int(d>1);replay+=1
        snap=c.Snapshot(state,j,tc,nc,rng.getstate());restore_ns+=time.perf_counter_ns()-start
        for b in fallbacks:
            out=c.continue_fallback(tr,fresh,snap,b,horizon);work+=out['transitions']
            suffix[j,b]=(out['utility'],out['cost'],out['success'],out['collisions'],tuple(actions[:j]+out['actions']))
    rr={(g['id'],b):suffix.get((first.get(g['id']),b),raw) for g in gates for b in fallbacks}
    return rr,dict(anchors=len(anchors),replay_steps=replay,transitions=t+replay+work,save_us=save_ns/1000,restore_replay_us=restore_ns/1000)

def main():
    rows=[]
    for seed in range(20801001,20801033):
        data=bench.prepare(seed)
        for h in (30,60,120):
            reference=bench.evaluate((*data[:-1],h),seed,c.gate_specs(c.protocol()),'direct')[0]
            strides=[1,4,8];random.Random(seed+h).shuffle(strides)
            for s in strides:
                tic=time.perf_counter();rr,r=reconstruct(data,seed,h,s);r['ms']=1000*(time.perf_counter()-tic)
                assert rr==reference
                if seed<=20801004:
                    tracemalloc.start();reconstruct(data,seed,h,s);r['peak_python_bytes']=tracemalloc.get_traced_memory()[1];tracemalloc.stop()
                rows.append(dict(seed=seed,horizon=h,stride=s,**r))
    with (OUT/'stride.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
if __name__=='__main__':main()
