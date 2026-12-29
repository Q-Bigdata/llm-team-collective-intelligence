
import json, itertools
from battery import *
out = []
for inst, L in [('MAT',4),('MAT',5),('NEG',4),('NEG',5),('EST',4),('TOM',4)]:
    res = []
    for s in range(6):
        it = GEN[inst](L, 3000 + s); tr = it['truth']
        if inst == 'MAT': perf = {f'm{j+1}': k for j, k in enumerate(tr['keys'])}
        elif inst == 'NEG': perf = tr['best']
        elif inst == 'EST': perf = {f'c{j+1}': a for j, a in enumerate(tr['answers'])}
        else: perf = {f'q{j+1}': a for j, a in enumerate(tr['answers'])}
        res.append(score(it, 'FINAL ANSWER: ' + json.dumps(perf))[0])
    print(inst, L, res, len(it['shared']) + sum(len(u) for u in (it['private_units'] or [])), tr.get('n_feasible'), flush=True)
    it = GEN[inst](L, 60000 + L); it['iid'] = f"{inst}-L{L}-pilot"; out.append(it)
json.dump(out, open('items_pilot2.json', 'w'))
print(GEN['MAT'](5, 1)['shared'][:1500])
print(GEN['NEG'](4, 1)['shared'])
