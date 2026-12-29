
import json, random, time, sys
from battery import *
lv = [1, 2, 3]
report = {}
for inst in ['GEN','MAT','LOG','EST','PLAN','NEG','CRIT','TOM']:
    for L in lv:
        t0 = time.time(); scores_true = []; scores_bad = []; meta = []
        for s in range(5):
            it = GEN[inst](L, 1000 + s)
            tr = it['truth']
            if inst == 'GEN':
                import itertools
                perf = {}
                for j, p in enumerate(tr['puzzles']):
                    perf[f'p{j+1}'] = [list(c) for c in itertools.combinations(p['nums'], tr['k']) if sum(c) == p['T']][:tr['cap']]
                meta.append([p['total'] for p in tr['puzzles']])
            elif inst == 'MAT': perf = {f'm{j+1}': k for j, k in enumerate(tr['keys'])}
            elif inst in ('LOG', 'TOM'): perf = {f'q{j+1}': a for j, a in enumerate(tr['answers'])}; meta.append(tr.get('n_clues', tr.get('orders')))
            elif inst == 'EST': perf = {f'c{j+1}': a for j, a in enumerate(tr['answers'])}
            elif inst == 'PLAN': perf = {f't{j+1}': p['optset'] for j, p in enumerate(tr['problems'])}
            elif inst == 'NEG': perf = tr['best']; meta.append(tr['n_feasible'])
            elif inst == 'CRIT': perf = {m['name']: [tr['slots'][m['slot']], m['room']] for m in tr['meetings']}; meta.append(len(tr['cons']))
            txt = 'blah\nFINAL ANSWER: ' + json.dumps(perf)
            scores_true.append(score(it, txt)[0])
            scores_bad.append(score(it, 'FINAL ANSWER: {}')[0])
            nchar = len(it['shared']) + sum(len(u) for u in (it['private_units'] or []))
        report[f'{inst}-{L}'] = dict(true=scores_true, empty=scores_bad, sec=round(time.time()-t0, 2), chars=nchar, meta=meta[:5])
        print(inst, L, report[f'{inst}-{L}'], flush=True)

for L in [1,2,3]:
    for s in range(3):
        it = GEN['TOM'](L, 70+s); print(L, it['truth']['answers'], it['truth']['reality'], it['truth']['n_false'])
it = GEN['TOM'](3, 7); print(it['shared'])
it = GEN['LOG'](2, 7); print(it['shared'][:900])
