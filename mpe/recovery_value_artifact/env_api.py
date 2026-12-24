"""Native MPE2 environment; dependency isolation, no simulator modifications."""
from pathlib import Path
import os,sys
os.environ.setdefault('PYGAME_HIDE_SUPPORT_PROMPT','1')
os.environ.setdefault('SDL_VIDEODRIVER','dummy')
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'vendor'))
import numpy as np
from mpe2 import simple_spread_v3

def make(horizon=100):
    return simple_spread_v3.parallel_env(N=3,local_ratio=.5,max_cycles=horizon,continuous_actions=False,render_mode=None)
def observations(obs):return np.stack([obs[f'agent_{i}'] for i in range(3)]).astype(np.float32)
def actions(a):return {f'agent_{i}':int(a[i]) for i in range(3)}
