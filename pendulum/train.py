"""Fixed-budget PPO training, exported actor validation and model lock."""
import hashlib
import json
import os
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'vendor'))
os.environ['OMP_NUM_THREADS']='1'
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.logger import configure
from stable_baselines3.common.vec_env import VecNormalize

torch.set_num_threads(1)
CFG=json.loads((ROOT/'PROTOCOL.json').read_text())

def export(model,name):
    pi=model.policy
    layers=[m for m in pi.mlp_extractor.policy_net if isinstance(m,torch.nn.Linear)]
    data={}
    for i,m in enumerate(layers+[pi.action_net]):
        data[f'w{i}']=m.weight.detach().cpu().numpy().copy()
        data[f'b{i}']=m.bias.detach().cpu().numpy().copy()
    data['log_std']=pi.log_std.detach().cpu().numpy().copy()
    obs=np.random.default_rng(934).normal(size=(1000,3)).astype(np.float32)
    with torch.no_grad():
        dist=pi.get_distribution(torch.as_tensor(obs)).distribution
        expected=dist.mean.cpu().numpy()
    x=obs
    for i in range(3):
        x=x@data[f'w{i}'].T+data[f'b{i}']
        if i<2:x=np.tanh(x)
    error=float(np.max(np.abs(x-expected)))
    assert np.allclose(x,expected,atol=2e-5,rtol=2e-5),error
    np.savez(ROOT/'models'/f'{name}.npz',**data)
    model.save(ROOT/'models'/name)
    return {'name':name,'max_actor_mean_export_error':error,'num_timesteps':model.num_timesteps}

def main():
    lock=json.loads((ROOT/'TRAINING_LOCK.json').read_text())
    for n,h in lock['sha256'].items():assert hashlib.sha256((ROOT/n).read_bytes()).hexdigest()==h,n
    reports=[];cfg=CFG['training']
    if (ROOT/'models/MODEL_LOCK.json').exists():raise RuntimeError('Models already frozen')
    for seed in cfg['seeds']:
        start=time.time()
        env=VecNormalize(make_vec_env('Pendulum-v1',n_envs=cfg['n_envs'],seed=seed),
                         norm_obs=False,norm_reward=True)
        keys=['n_steps','batch_size','n_epochs','learning_rate','gamma','gae_lambda','clip_range','ent_coef','vf_coef','max_grad_norm']
        model=PPO('MlpPolicy',env,seed=seed,device='cpu',verbose=0,
                  policy_kwargs={'net_arch':dict(pi=[64,64],vf=[64,64])},**{k:cfg[k] for k in keys})
        logdir=ROOT/'results'/f'train_{seed}'
        model.set_logger(configure(str(logdir),['csv']))
        model.learn(total_timesteps=cfg['advice_checkpoint_steps'])
        if seed==131:reports.append(export(model,'advice'))
        model.learn(total_timesteps=cfg['fallback_checkpoint_steps']-cfg['advice_checkpoint_steps'],reset_num_timesteps=False)
        reports.append(export(model,f'ppo{seed}'))
        env.close()
        (ROOT/'results/TRAIN_STATUS.json').write_text(json.dumps({'completed_seeds':[131,132,133][:len([x for x in reports if x['name']!='advice'])],'reports':reports,'last_seed_seconds':time.time()-start},indent=2))
        print(json.dumps({'seed':seed,'steps':model.num_timesteps,'seconds':time.time()-start}),flush=True)
    files=list((ROOT/'models').glob('*.npz'))+list((ROOT/'models').glob('*.zip'))
    payload={'phase':'after_fixed_training_before_formal_outcomes','reports':reports,
             'sha256':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(files)}}
    (ROOT/'models/MODEL_LOCK.json').write_text(json.dumps(payload,indent=2)+'\n')
    print('Models frozen',flush=True)

if __name__=='__main__':main()
