import json,time
import core as c
from train import teacher
rows=[];start=time.time()
for seed in c.CFG['seeds']['development']:
    s=c.checkpoint(seed);values={b:[] for b in c.MODES}
    for draw in range(4):
        for b in c.MODES:values[b].append(c.suffix(s,b,(seed,0),draw))
    row={'seed':seed,'values':values,'means':{b:sum(v)/len(v) for b,v in values.items()}};rows.append(row);print(json.dumps(row['means']),flush=True)
print('seconds',time.time()-start)
(c.ROOT/'results/DEVELOPMENT.json').write_text(json.dumps(rows,indent=2)+'\n')
print(c.exact_test(c.CFG['seeds']['development'][0]))
