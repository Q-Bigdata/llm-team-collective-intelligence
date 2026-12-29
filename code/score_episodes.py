"""Score raw episode JSONL files against items.
usage: python3 score_episodes.py items.json out.csv raw1.jsonl [raw2.jsonl ...]
"""
import json, sys, csv
import numpy as np
from battery import score, extract_json

def gini(x):
    x = np.sort(np.asarray(x, float))
    n = len(x)
    if n == 0 or x.sum() == 0:
        return 0.0
    return float((2 * np.arange(1, n + 1) - n - 1).dot(x) / (n * x.sum()))

def tok(u):
    if not u:
        return 0, 0
    tot = sum(int(u.get(k) or 0) for k in ('input_tokens', 'cache_read_input_tokens', 'cache_creation_input_tokens', 'output_tokens'))
    return tot, int(u.get('output_tokens') or 0)

items = {it['iid']: it for it in json.load(open(sys.argv[1]))}
rows = []
seen = {}
for path in sys.argv[3:]:
    for line in open(path):
        if not line.strip():
            continue
        d = json.loads(line)
        if not d.get('done'):
            continue
        seen[d['spec']['eid']] = d          # last record wins (re-runs)
for eid, d in seen.items():
    sp = d['spec']; it = items[d['item_id']]
    sc, parsed = score(it, d['final_text'] or '')
    toks = [tok(c.get('usage')) for c in d['calls']]
    n = 1 if sp['kind'] == 'solo' else len(sp['models'])
    words = [0] * n; turns = [0] * n
    for c in d['calls']:
        if c['tag'] != 'solo':
            words[c['member']] += len((c.get('text') or '').split())
            turns[c['member']] += 1
    nexts = [c.get('next_parsed') for c in d['calls'] if 'next_parsed' in c]
    row = dict(eid=eid, kind=sp['kind'], inst=it['inst'], level=it['level'], iid=it['iid'],
               model=sp.get('model', ''), models='|'.join(sp.get('models', [])), persona=sp.get('persona', ''),
               personas='|'.join(sp.get('personas', [])), protocol=sp.get('protocol', ''), size=n,
               team_id=sp.get('team_id', ''), arm=sp.get('arm', ''), rep=sp.get('rep', ''),
               score=sc, parsed=int(parsed), n_calls=len(d['calls']),
               n_err=sum(1 for c in d['calls'] if c.get('err')),
               n_trunc=sum(1 for c in d['calls'] if c.get('stop') == 'max_tokens'),
               final_trunc=int(bool(d['calls']) and d['calls'][-1].get('stop') == 'max_tokens'),
               tokens=sum(t[0] for t in toks), out_tokens=sum(t[1] for t in toks),
               words_total=sum(words), word_gini=gini(words) if n > 1 else 0.0,
               turn_gini=gini(turns) if n > 1 else 0.0,
               silent=sum(1 for w in words if w == 0) if n > 1 else 0,
               next_ok=(sum(x is not None for x in nexts) / len(nexts)) if nexts else '',
               final_member=d['calls'][-1]['member'] if d['calls'] else '')
    rows.append(row)
with open(sys.argv[2], 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader(); w.writerows(rows)
print(len(rows), 'episodes scored')
