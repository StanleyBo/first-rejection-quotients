#!/usr/bin/env python3
from __future__ import annotations

import csv
import json
import math
import sys
from collections import Counter, defaultdict
from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np

HERE=Path(__file__).resolve().parent
UNIFIED=HERE.parent/"unified_fourrooms"
sys.path.insert(0,str(UNIFIED))
import run_factorial as uf  # noqa:E402

H=50

def snapshot(state:dict[str,Any],terminal:bool)->tuple:
    return (tuple(state["agent"]),tuple(state["goal"]),tuple(sorted(map(tuple,state["obstacles"]))),int(state["size"]),bool(terminal))

def obs(state):
    return {"agent":tuple(state["agent"]),"goal":tuple(state["goal"]),"obstacles":list(map(tuple,state["obstacles"])),"size":int(state["size"])}

def move(state,action):
    if action=="Stay": return
    nxt=uf._next_cell(tuple(state["agent"]),action)
    if 0<=nxt[0]<state["size"] and 0<=nxt[1]<state["size"] and nxt not in state["obstacles"]: state["agent"]=nxt

def fire(gate,t,state,frozen,center,base):
    o=obs(state); raw,gap,supported=uf.best_action(o,frozen); p=base["environment"]["gate_parameters"]
    if gate=="always_accept": return raw is None
    if gate=="age": return t>=int(p["age_threshold"])
    if gate=="radius": return max(abs(o["agent"][0]-center[0]),abs(o["agent"][1]-center[1]))>int(p["radius_threshold"])
    if gate=="no_ascent": return not uf.has_ascent(o,frozen)
    if gate=="action_gap": return not(supported and raw is not None and gap>2*float(p["action_gap_epsilon"]))
    raise ValueError(gate)

def apply_event(state,failure,construct):
    if failure in ("content","joint"): state["obstacles"].add(tuple(construct["block"]))
    if failure in ("support","joint"): state["agent"]=tuple(construct["displaced"])

def local_action(state): return uf.I0_greedy_local(obs(state))

def raw_action(state,frozen):
    a,_g,_s=uf.best_action(obs(state),frozen); return a

def continue_raw(state,frozen,failure,construct,start_t,event_applied,first_action):
    s=deepcopy(state); applied=event_applied; t=start_t; move(s,first_action)
    if tuple(s["agent"])==tuple(s["goal"]): return 1
    t+=1
    while t<H:
        if not applied and t==int(construct["event_time"]) and failure!="none": apply_event(s,failure,construct); applied=True
        a=raw_action(s,frozen) or local_action(s); move(s,a)
        if tuple(s["agent"])==tuple(s["goal"]): return 1
        t+=1
    return 0

def kappa(state,frozen,failure,construct,t,event_applied):
    raw=raw_action(state,frozen) or local_action(state)
    fallback=local_action(state)
    return continue_raw(state,frozen,failure,construct,t,event_applied,fallback)-continue_raw(state,frozen,failure,construct,t,event_applied,raw)

def trajectory(seed,severity,failure,gate,base):
    e=base["environment"]; proto=uf.Protocol(env_id=e["id"],max_steps=H,patch_half=int(e["message_patch_half_width"]),conf_radius=int(e["confidence_radius"]),delta_start=10**9,t_refresh=10**9)
    env=uf.make_env(proto,seed); initial=uf.extract_world(env); env.close()
    construct=uf.make_construct(initial,severity,base["severity_schedule"][severity],int(e["message_patch_half_width"]),seed)
    if construct is None: return None
    state={"agent":tuple(initial["agent"]),"goal":tuple(initial["goal"]),"obstacles":set(map(tuple,initial["obstacles"])),"size":int(initial["size"])}
    frozen=uf.bfs_values(initial); center=tuple(initial["agent"]); latched=False; applied=False; trace=[]; success=0
    for t in range(H):
        if not applied and t==int(construct["event_time"]) and failure!="none": apply_event(state,failure,construct); applied=True
        if tuple(state["agent"])==tuple(state["goal"]): success=1
        if success:
            trace.append({"state":snapshot(state,True),"active":False,"g":0,"kappa":0,"latch":latched})
            continue
        fired=fire(gate,t,state,frozen,center,base)
        if gate not in ("always_accept",): latched=latched or fired; fired=latched
        kap=0 if gate=="always_accept" else kappa(state,frozen,failure,construct,t,applied)
        trace.append({"state":snapshot(state,False),"active":True,"g":int(fired),"kappa":int(kap),"latch":latched})
        raw=raw_action(state,frozen)
        action=local_action(state) if fired or raw is None else raw
        move(state,action)
        if tuple(state["agent"])==tuple(state["goal"]): success=1
    return {"success":success,"trace":trace,"construct":construct,"frozen":frozen,"center":center,"initial":initial}

def gate_on_reference(reference,gate,failure,base):
    latched=False; out=[]; applied=False; construct=reference["construct"]; frozen=reference["frozen"]; center=reference["center"]
    for t,row in enumerate(reference["trace"]):
        if not row["active"]: out.append({"state":row["state"],"g":0,"kappa":0,"latch":latched}); continue
        st={"agent":row["state"][0],"goal":row["state"][1],"obstacles":set(row["state"][2]),"size":row["state"][3]}
        applied=applied or (failure!="none" and t>=int(construct["event_time"]))
        fired=fire(gate,t,st,frozen,center,base); latched=latched or fired
        out.append({"state":row["state"],"g":int(latched),"kappa":int(kappa(st,frozen,failure,construct,t,applied)),"latch":latched})
    return out

def empirical_tv(keys_a,keys_b):
    ca,cb=Counter(keys_a),Counter(keys_b); n=len(keys_a)
    return .5*sum(abs(ca[k]-cb[k]) for k in set(ca)|set(cb))/n

def analyze_regime(failure,units,base,logged):
    gates=("no_ascent","radius"); deploy={g:[] for g in gates}; refs={g:[] for g in gates}; outcomes={g:[] for g in gates}; baseline=[]
    for seed,severity in units:
        ref=trajectory(seed,severity,failure,"always_accept",base); baseline.append(ref["success"])
        for g in gates:
            tr=trajectory(seed,severity,failure,g,base); deploy[g].append(tr["trace"]); outcomes[g].append(tr["success"]); refs[g].append(gate_on_reference(ref,g,failure,base))
            expected=logged[(seed,failure,severity,g,"local")]
            if tr["success"]!=expected: raise RuntimeError(f"replay mismatch {seed} {failure} {severity} {g}: {tr['success']} != {expected}")
        expected_b=logged[(seed,failure,severity,"always_accept","local")]
        if ref["success"]!=expected_b: raise RuntimeError("baseline replay mismatch")
    n=len(units); dmu=0.; deployed_terms={g:0. for g in gates}; omega={g:0. for g in gates}; refined={g:0. for g in gates}; time_rows=[]
    for t in range(H):
        row={"t":t}
        for g in gates:
            fd=np.asarray([deploy[g][i][t]["g"]*deploy[g][i][t]["kappa"] for i in range(n)],float)
            fm=np.asarray([refs[g][i][t]["g"]*refs[g][i][t]["kappa"] for i in range(n)],float)
            kd=[(units[i],deploy[g][i][t]["state"],deploy[g][i][t]["latch"]) for i in range(n)]
            km=[(units[i],refs[g][i][t]["state"],refs[g][i][t]["latch"]) for i in range(n)]
            tv=empirical_tv(kd,km); kt=max(np.max(np.abs(fd)),np.max(np.abs(fm))) if n else 0
            deployed_terms[g]+=float(fd.mean()); omega[g]+=tv; refined[g]+=kt*tv
            row[f"tv_{g}"]=tv; row[f"K_{g}"]=float(kt); row[f"Edeploy_{g}"]=float(fd.mean()); row[f"Emu_{g}"]=float(fm.mean())
        dmu+=row["Emu_no_ascent"]-row["Emu_radius"]; time_rows.append(row)
    delta=float(np.mean(outcomes["no_ascent"])-np.mean(outcomes["radius"])); identity={g:deployed_terms[g]-(float(np.mean(outcomes[g]))-float(np.mean(baseline))) for g in gates}
    K=max(max(r[f"K_{g}"] for r in time_rows) for g in gates); coarse=2*K*(omega[gates[0]]+omega[gates[1]]); timewise=2*(refined[gates[0]]+refined[gates[1]])
    return {"failure":failure,"n_seed_severity_units":n,"deployed_contrast":delta,"reference_contrast_D":dmu,"absolute_deploy_minus_reference":abs(delta-dmu),"K_abs":K,"Omega":omega,"coarse_2K_correction":coarse,"timewise_2K_t_correction":timewise,"coarse_sign_certificate":bool((dmu>coarse) if delta>0 else (dmu<-coarse)),"timewise_sign_certificate":bool((dmu>timewise) if delta>0 else (dmu<-timewise)),"exact_identity_residual":identity,"mean_success":{"baseline":float(np.mean(baseline)),**{g:float(np.mean(outcomes[g])) for g in gates}},"time_rows":time_rows}

def main()->int:
    base=json.loads((UNIFIED/"PROTOCOL.json").read_text()); rows=[r for r in csv.DictReader((UNIFIED/"confirmation/episodes.csv").open()) if r["valid"]=="1"]
    logged={(int(r["seed"]),r["failure"],r["severity"],r["gate"],r["fallback"]):int(r["success"]) for r in rows}
    units=sorted({(int(r["seed"]),r["severity"]) for r in rows})
    results=[analyze_regime(f,units,base,logged) for f in ("support","content")]
    toy={"K":1.0,"omega_1":0.2,"omega_2":0.3,"reference_contrast":0.0,"deployed_contrast":0.5,"absolute_error":0.5,"coarse_bound":0.5,"tight":True,"construction":"mu is a point mass with both reference functions zero; gate-1 shifts 0.2 mass to a state with f1=+1 and gate-2 shifts 0.3 mass to a disjoint state with f2=-1."}
    toy["coarse_bound_under_abs_K_convention"]=1.0
    toy["note"]="The K(omega_1+omega_2) equality uses K as an oscillation bound. Under |f|<=K, the universally valid bound is 2K(omega_1+omega_2)."
    out={"status":"post_confirmation_diagnostic","reference_law":"always_accept|local paired empirical history law","history_key":"seed, severity, physical state, modified obstacles, terminal status, and gate-specific latch","tv_convention":"TV=0.5*L1; therefore |f|<=K implies the universal 2K*TV bound","n_units":len(units),"regimes":results,"toy_tightness":toy,"all_replayed_outcomes_match_frozen_log":True}
    (HERE/"ANALYSIS.json").write_text(json.dumps(out,indent=2)+"\n"); print(json.dumps({"n_units":len(units),"regimes":[{k:r[k] for k in ("failure","deployed_contrast","reference_contrast_D","absolute_deploy_minus_reference","coarse_2K_correction","timewise_2K_t_correction","coarse_sign_certificate","timewise_sign_certificate","exact_identity_residual")} for r in results]},indent=2)); return 0

if __name__=="__main__": raise SystemExit(main())
