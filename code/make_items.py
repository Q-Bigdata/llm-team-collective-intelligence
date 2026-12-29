
import json, sys
from battery import GEN
mode = sys.argv[1]
out = []
if mode == 'pilot':
    for inst in ['GEN','MAT','LOG','EST','PLAN','NEG','CRIT','TOM']:
        for L in [1,2,3]:
            it = GEN[inst](L, 50000 + L); it['iid'] = f"{inst}-L{L}-pilot"; out.append(it)
else:
    levels = json.loads(sys.argv[2])          # {"GEN":2, ...}
    nrep = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    for inst, L in levels.items():
        for r in range(nrep):
            it = GEN[inst](L, 900000 + 1000*r + L); it['iid'] = f"{inst}-L{L}-r{r}"; out.append(it)
json.dump(out, open(f"items_{mode}.json", "w"))
print(len(out), "items")
