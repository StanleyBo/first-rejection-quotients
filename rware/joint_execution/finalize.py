"""Finish staged experiment without inspecting audit before selections are locked."""
import json
import subprocess
import sys
import time
from datetime import datetime,timezone
from pathlib import Path

ROOT=Path(__file__).resolve().parent
cfg=json.loads((ROOT/'PROTOCOL.json').read_text())

def status(stage,**extra):
    row=dict(stage=stage,updated_utc=datetime.now(timezone.utc).isoformat(),**extra)
    (ROOT/'results/PIPELINE_STATUS.json').write_text(json.dumps(row,indent=2)+'\n')
    print(json.dumps(row),flush=True)

def wait_for(stage):
    target=len(cfg['layouts'])*cfg['seed_blocks'][stage]['n']
    deadline=time.monotonic()+3600
    while True:
        n=len(list((ROOT/'results'/stage).glob('*.json')))
        if n==target: return
        status('waiting_'+stage,completed=n,expected=target)
        if time.monotonic()>deadline: raise TimeoutError(stage)
        time.sleep(30)

def run(script,*args):
    subprocess.run([sys.executable,script,*args],cwd=ROOT,check=True)

try:
    wait_for('selection')
    status('locking_selection')
    if not (ROOT/'results/SELECTION_CHOICES_LOCK.json').exists(): run('lock_choices.py')
    wait_for('audit')
    status('analyzing_formal')
    run('analyze.py')
    status('isolated_timing')
    run('run.py','timing')
    status('reporting')
    run('report.py')
    status('complete')
except Exception as exc:
    status('failed',error=repr(exc))
    raise
