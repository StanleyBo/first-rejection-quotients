"""Frozen float32 NumPy GRUCell implementation, validated against Torch."""
from env_api import np

def step(obs,h,w):
    gi=obs@w['gru_weight_ih'].T+w['gru_bias_ih'];gh=h@w['gru_weight_hh'].T+w['gru_bias_hh']
    ir,iz,inn=np.split(gi,3,axis=-1);hr,hz,hn=np.split(gh,3,axis=-1)
    r=1/(1+np.exp(-(ir+hr)));z=1/(1+np.exp(-(iz+hz)));n=np.tanh(inn+r*hn)
    new=(1-z)*n+z*h
    return new@w['actor_weight'].T+w['actor_bias'],new
