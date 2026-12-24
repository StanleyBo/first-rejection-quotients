"""Frozen-recipe goal-conditioned recurrent imitation and dataset aggregation."""
import itertools,json,time,argparse,hashlib
from env_api import ROOT,np,make,observations,actions
import torch
from torch import nn
from actors import step
torch.set_num_threads(1)
CFG=json.loads((ROOT/'PROTOCOL.json').read_text())['recovery']
PERMS=list(itertools.permutations(range(3)))

def assignments(obs):
    pos=obs[:,2:4];land=obs[0,4:10].reshape(3,2)+pos[0]
    return sorted(PERMS,key=lambda p:(sum(float(np.linalg.norm(pos[i]-land[p[i]])) for i in range(3)),p))

def inputs(obs,goals):
    rel=np.stack([obs[i,4+2*int(goals[i]):6+2*int(goals[i])] for i in range(3)])
    return np.concatenate([obs,rel],axis=1).astype(np.float32)

def teacher(obs,goals):
    forces=np.array([[0,0],[-1,0],[1,0],[0,-1],[0,1]],float)
    out=[]
    for i in range(3):
        goal=obs[i,4+2*int(goals[i]):6+2*int(goals[i])];vel=obs[i,:2]
        vn=.75*vel[None,:]+.5*forces;delta=.1*vn
        score=((goal[None,:]-delta)**2).sum(axis=1)+.035*(vn**2).sum(axis=1)
        others=obs[i,10:14].reshape(2,2)
        distance=np.linalg.norm(others[None,:,:]-delta[:,None,:],axis=-1)
        score+=.3*(np.maximum(0,.18-distance)**2).sum(axis=1)
        out.append(int(np.argmin(score)))
    return np.array(out)

class Policy(nn.Module):
    def __init__(self):
        super().__init__();self.gru=nn.GRUCell(20,CFG['hidden']);self.actor=nn.Linear(CFG['hidden'],5)
    def forward(self,o,h):
        h=self.gru(o,h);return self.actor(h),h

def export(net,name):
    d={k.replace('.','_'):v.detach().numpy() for k,v in net.state_dict().items()}
    np.savez(ROOT/'models'/f'{name}.npz',**d)
    gen=np.random.default_rng(33910001);o=gen.normal(size=(100,20)).astype('float32');h=gen.normal(size=(100,32)).astype('float32')
    with torch.no_grad():lo,hn=net(torch.from_numpy(o),torch.from_numpy(h))
    a,b=step(o,h,d);assert np.allclose(lo.numpy(),a,atol=2e-5,rtol=2e-5) and np.allclose(hn.numpy(),b,atol=2e-5,rtol=2e-5)

def train(seed):
    torch.manual_seed(seed);rng=np.random.default_rng(seed);net=Policy();opt=torch.optim.Adam(net.parameters(),lr=CFG['learning_rate'])
    data=[];logs=[];start=time.time();L=CFG['sequence_length'];B=CFG['batch_sequences']
    for stage in range(CFG['dagger_rounds']):
        returns=[]
        for e in range(CFG['episodes_per_round']):
            env=make();obs=observations(env.reset(seed=CFG['training_seeds_start']+seed*1000+stage*100+e)[0]);goals=PERMS[(e+stage)%6];h=torch.zeros(3,32);oo=[];aa=[];total=0
            for t in range(100):
                x=inputs(obs,goals);target=teacher(obs,goals);oo.append(x);aa.append(target)
                with torch.no_grad():lo,h=net(torch.from_numpy(x),h)
                chosen=target if stage==0 else torch.distributions.Categorical(logits=lo/CFG['evaluation_temperature']).sample().numpy()
                ob,r,_,_,_=env.step(actions(chosen));obs=observations(ob);total+=np.mean(list(r.values()))
            env.close();data.append((np.array(oo),np.array(aa)));returns.append(total)
        # Random contiguous chunks; start each with zero state and train the full
        # chunk. The goal commitment is explicit input; this is not a claim that
        # hidden GRU history alone is the indispensable information.
        n=CFG['updates_first_round'] if stage==0 else CFG['updates_later_round']
        for u in range(n):
            rows=rng.integers(0,len(data),size=B);beg=rng.integers(0,101-L,size=B)
            xx=np.stack([data[i][0][b:b+L] for i,b in zip(rows,beg)],axis=1).reshape(L,B*3,20)
            yy=np.stack([data[i][1][b:b+L] for i,b in zip(rows,beg)],axis=1).reshape(L,B*3)
            h=torch.zeros(B*3,32);loss=0
            for t in range(L):
                lo,h=net(torch.from_numpy(xx[t]),h);loss+=nn.functional.cross_entropy(lo,torch.from_numpy(yy[t]))
            opt.zero_grad();(loss/L).backward();nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step()
        export(net,f'bc{seed}_round{stage}')
        record={'seed':seed,'round':stage,'dataset_episodes':len(data),'collection_return':float(np.mean(returns)),'last_loss':float(loss.detach()/L),'seconds':time.time()-start};logs.append(record);print(json.dumps(record),flush=True)
        (ROOT/'results'/f'train_{seed}.json').write_text(json.dumps(logs,indent=2)+'\n')
    export(net,f'bc{seed}')
    # Keep training examples for reproducibility; no test context enters them.
    np.savez_compressed(ROOT/'results'/f'train_data_{seed}.npz',observations=np.stack([x[0] for x in data]),teacher_actions=np.stack([x[1] for x in data]))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True);a=p.parse_args();assert a.seed in CFG['seeds'];train(a.seed)
