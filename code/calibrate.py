import json
import pandas as pd
df = pd.read_csv('pilot_scores.csv')
df['base'] = df['eid'].str.replace('-fx', '', regex=False)
df['is_fx'] = df['eid'].str.endswith('-fx')
df = df.sort_values('is_fx').groupby('base').tail(1)       # prefer re-run over truncated original
solo = df[(df.kind == 'solo') & (~df.model.astype(str).str.contains('sonnet-4-5'))]
art = (solo.parsed == 0) & (solo.final_trunc == 1) & (solo.n_calls == 1)   # truncated before finalize step existed
print('excluded truncation-artifact rows:', int(art.sum()))
solo = solo[~art]
tab = solo.pivot_table(index=['inst', 'level'], columns='model', values='score')
pd.set_option('display.width', 250)
print(tab.round(2).to_string())
print('\nparse rate by model:', solo.groupby('model').parsed.mean().round(2).to_dict())
print('final trunc rate:', solo.groupby('model').final_trunc.mean().round(2).to_dict())
print('tokens per call by model:', (solo.groupby('model').tokens.sum() / solo.groupby('model').n_calls.sum()).round(0).to_dict())
choice = {}
for inst in tab.index.get_level_values(0).unique():
    best = None
    levels = sorted(tab.loc[inst].index)
    for L in levels:
        r = tab.loc[(inst, L)]
        ok = not ((r > 0.9).any() or (r < 0.1).all())     # PAP s.4: no model above 0.9, not all below 0.1
        d = abs(r.mean() - 0.5)
        if ok and (best is None or d <= best[0]):   # ties -> harder level
            best = (d, L)
    if best is None:   # fallback: closest mean to 0.5 regardless of constraint
        best = min((abs(tab.loc[(inst, L)].mean() - 0.5), -L) for L in levels); best = (best[0], -best[1])
    choice[inst] = best[1]
print('\nCHOICE', json.dumps(choice))
teams = df[df.kind == 'team']
print(teams[['eid', 'score', 'parsed', 'n_calls', 'n_err', 'n_trunc', 'tokens', 'word_gini', 'silent', 'next_ok']].to_string())

import subprocess, sys
json.dump(choice, open('levels.json', 'w'))
