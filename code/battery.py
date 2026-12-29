"""Procedurally generated, exactly scored task battery for LLM-team collective intelligence.

Instruments: GEN, MAT, LOG, EST, PLAN, NEG (battery), CRIT (criterion), TOM (individual).
Every generator returns a dict with keys:
  inst, level, seed, shared (str, given to every member), private (list[str] or None; distributed info parts),
  fmt (str: answer-format instruction), truth (scoring data, never shown to agents).
Distributed instruments (NEG, CRIT) store `private_units` (list of str units) that are partitioned among n members
at run time by `partition(units, n)`; solo agents receive all units.
"""
import itertools, json, math, random, re

# ---------------------------------------------------------------- answer parsing
def extract_json(text):
    """Return the JSON object following the last 'FINAL ANSWER' marker (lenient)."""
    if not text:
        return None
    idx = text.upper().rfind('FINAL ANSWER')
    seg = text[idx:] if idx >= 0 else text
    start = seg.find('{')
    if start < 0:
        return None
    depth = 0
    for i in range(start, len(seg)):
        ch = seg[i]
        if ch == '{':
            depth += 1
        elif ch == '}':
            depth -= 1
            if depth == 0:
                blob = seg[start:i + 1]
                for cand in (blob, re.sub(r',\s*([}\]])', r'\1', blob)):
                    try:
                        return json.loads(cand)
                    except Exception:
                        pass
                return None
    return None

def norm(s):
    return re.sub(r'[^a-z0-9]', '', str(s).lower())

def partition(units, n):
    """Deterministic round-robin partition of private units across n members."""
    parts = [[] for _ in range(n)]
    for i, u in enumerate(units):
        parts[i % n].append(u)
    return parts

# ---------------------------------------------------------------- GEN: subset-sum brainstorming
GEN_LEVELS = {1: dict(N=14, k=3, cap=30), 2: dict(N=18, k=4, cap=40), 3: dict(N=22, k=4, cap=40)}

def gen_GEN(level, seed):
    rng = random.Random(seed)
    P = GEN_LEVELS[level]
    subs = []
    for part in range(2):
        for _ in range(500):
            nums = sorted(rng.sample(range(1, 61), P['N']))
            sums = {}
            for c in itertools.combinations(nums, P['k']):
                sums.setdefault(sum(c), []).append(c)
            # choose target with count in a band
            lo, hi = (12, 30) if level == 1 else (25, 60)
            cands = [t for t, v in sums.items() if lo <= len(v) <= hi]
            if cands:
                T = rng.choice(cands)
                subs.append(dict(nums=nums, T=T, total=len(sums[T])))
                break
    shared = ("Brainstorming task. For each of the two puzzles below, list as many DIFFERENT sets of exactly "
              f"{P['k']} distinct numbers taken from the given list whose sum equals the target. Order inside a set does not matter. "
              f"Each valid new set earns credit; each invalid set (wrong sum, wrong size, or a number not in the list) loses half a credit. "
              f"List at most {P['cap']} sets per puzzle.\n")
    for j, s in enumerate(subs):
        shared += f"Puzzle {j+1}: numbers = {s['nums']}; target = {s['T']}.\n"
    fmt = ('FINAL ANSWER: {"p1": [[a,b,c' + (',d' if P['k'] == 4 else '') + '], ...], "p2": [[...], ...]}')
    return dict(inst='GEN', level=level, seed=seed, shared=shared, private_units=None, fmt=fmt,
                truth=dict(k=P['k'], cap=P['cap'], puzzles=subs))

def score_GEN(item, ans):
    if not isinstance(ans, dict):
        return 0.0
    t = item['truth']; out = []
    for j, s in enumerate(t['puzzles']):
        lst = ans.get(f'p{j+1}', [])
        if not isinstance(lst, list):
            lst = []
        nums = set(s['nums']); seen = set(); valid = invalid = 0
        for x in lst[:t['cap']]:
            try:
                tup = tuple(sorted(int(v) for v in x))
            except Exception:
                invalid += 1; continue
            if tup in seen:
                continue
            seen.add(tup)
            if len(tup) == t['k'] and len(set(tup)) == t['k'] and set(tup) <= nums and sum(tup) == s['T']:
                valid += 1
            else:
                invalid += 1
        denom = min(s['total'], t['cap'])
        out.append(max(0.0, (valid - 0.5 * invalid)) / denom)
    return float(min(1.0, sum(out) / len(out)))

# ---------------------------------------------------------------- MAT: text matrix reasoning
SHAPES = ['triangle', 'square', 'pentagon', 'hexagon', 'heptagon']   # ordered by number of sides
COLORS = ['red', 'blue', 'green', 'yellow', 'purple']
SIZES = ['tiny', 'small', 'medium', 'large', 'huge']
FILLS = ['solid', 'striped', 'dotted', 'hollow']
MAT_LEVELS = {1: 2, 2: 3, 3: 4, 4: 5, 5: 5}   # number of varying attributes

def _mat_rule(rng, attr, kind):
    """Return a 3x3 grid of values for one attribute under rule `kind`."""
    vals = {'shape': SHAPES, 'color': COLORS, 'size': SIZES, 'fill': FILLS, 'count': list(range(1, 10))}[attr]
    if kind == 'constant':
        v = rng.sample(vals, 3)
        return [[v[r]] * 3 for r in range(3)]
    if kind == 'progression':
        if attr == 'count':
            step = rng.choice([1, 2])
            return [[b + step * c for c in range(3)] for b in [rng.randint(1, 9 - 2 * step) for _ in range(3)]]
        ordered = vals if attr in ('shape', 'size') else None
        if ordered is None:
            kind = 'distribute'
        else:
            step = 1
            grid = []
            for r in range(3):
                b = rng.randint(0, len(ordered) - 3)
                grid.append([ordered[b + c] for c in range(3)])
            return grid
    if kind == 'arithmetic':   # count only: third = first + second
        grid = []
        for r in range(3):
            a, b = rng.randint(1, 4), rng.randint(1, 4)
            grid.append([a, b, a + b])
        return grid
    # distribute-three: each row a permutation of the same three values (Latin square)
    v = rng.sample(vals, 3)
    shift = rng.choice([1, 2])
    return [[v[(c + shift * r) % 3] for c in range(3)] for r in range(3)]

def _cell_text(c):
    n = c['count']
    shp = c['shape'] + ('s' if n > 1 else '')
    return f"{n} {c['size']} {c['color']} {c['fill']} {shp}"

def _grid_rule(rng, attr, kind, K):
    """K x K grid of values for one attribute (row-wise rule)."""
    pools = {'shape': SHAPES, 'color': COLORS, 'size': SIZES, 'fill': FILLS, 'count': list(range(1, 10))}
    vals = pools[attr]
    if kind == 'progression':
        if attr == 'count':
            step = rng.choice([1, 2]) if K == 3 else 1
            return [[b + step * c for c in range(K)] for b in [rng.randint(1, 9 - (K - 1) * step) for _ in range(K)]]
        return [[vals[b + c] for c in range(K)] for b in [rng.randint(0, len(vals) - K) for _ in range(K)]]
    if kind == 'arithmetic':
        g = []
        for r in range(K):
            row = [rng.randint(1, 3) for _ in range(K - 1)]
            g.append(row + [sum(row)])
        return g
    v = rng.sample(vals, K)
    shift = rng.choice([s for s in range(1, K) if math.gcd(s, K) == 1])
    return [[v[(c + shift * r) % K] for c in range(K)] for r in range(K)]

def gen_MAT(level, seed, n_items=5):
    rng = random.Random(seed)
    attrs = ['count', 'shape', 'color', 'size', 'fill']
    pools = {'shape': SHAPES, 'color': COLORS, 'size': SIZES, 'fill': FILLS, 'count': list(range(1, 10))}
    K = 4 if level == 5 else 3
    items = []
    for it in range(n_items):
        nvary = MAT_LEVELS[level]
        vary = rng.sample(attrs, nvary)
        grids = {}; rules = {}
        for a in attrs:
            if a in vary:
                opts = ['progression', 'distribute'] + (['arithmetic'] if a == 'count' and level >= 3 else [])
                if a in ('color', 'fill') or (a == 'size' and K == 4 and False):
                    opts = ['distribute']
                if a == 'fill' and K == 4:
                    opts = ['distribute']
                k = rng.choice(opts)
                g = _grid_rule(rng, a, k, K)
                direction = 'row'
                if level >= 4 and rng.random() < 0.5:
                    g = [list(x) for x in zip(*g)]; direction = 'col'
                grids[a] = g; rules[a] = (k, direction)
            else:
                v = rng.choice(pools[a] if a != 'count' else [1, 2, 3, 4]); grids[a] = [[v] * K for _ in range(K)]
                rules[a] = ('fixed', '-')
        cells = [[{a: grids[a][r][c] for a in attrs} for c in range(K)] for r in range(K)]
        correct = cells[K - 1][K - 1]
        opts = [dict(correct)]; tries = 0
        nchg = [1] if level >= 4 else [1, 1, 2]
        while len(opts) < 8 and tries < 1000:
            tries += 1
            d = dict(correct)
            for a in rng.sample(attrs, rng.choice(nchg)):
                d[a] = rng.choice([v for v in pools[a] if v != correct[a]])
            if all(_cell_text(d) != _cell_text(o) for o in opts):
                opts.append(d)
        rng.shuffle(opts)
        key = 'ABCDEFGH'[[_cell_text(o) for o in opts].index(_cell_text(correct))]
        rows = [' | '.join(_cell_text(cells[r][c]) if (r, c) != (K - 1, K - 1) else '?' for c in range(K)) for r in range(K)]
        text = f"Matrix {it+1}:\n" + '\n'.join(f"  Row {r+1}: {rows[r]}" for r in range(K)) + "\n  Options: " + \
               '; '.join(f"({'ABCDEFGH'[i]}) {_cell_text(o)}" for i, o in enumerate(opts))
        items.append(dict(text=text, key=key, rules=rules))
    dirn = ("along each row, or for some attributes along each column instead, " if level >= 4 else "along each row ")
    shared = (f"Matrix reasoning task. Each matrix is a {K} x {K} grid of cells described in words. Every attribute "
              f"(count, size, colour, fill, shape) follows a consistent rule {dirn}(for example constant, "
              "increasing in a fixed order, a set of values that appears once in every row, or last = sum of the others). "
              "Choose the option that correctly completes the missing cell '?' of each matrix.\n\n" +
              '\n\n'.join(i['text'] for i in items))
    fmt = 'FINAL ANSWER: {"m1": "A", "m2": "C", ...} (one letter per matrix)'
    return dict(inst='MAT', level=level, seed=seed, shared=shared, private_units=None, fmt=fmt,
                truth=dict(keys=[i['key'] for i in items], rules=[i['rules'] for i in items]))

def score_MAT(item, ans):
    if not isinstance(ans, dict):
        return 0.0
    keys = item['truth']['keys']
    ok = 0
    for j, k in enumerate(keys):
        v = str(ans.get(f'm{j+1}', '')).strip().upper()
        v = re.sub(r'[^A-H]', '', v)[:1]
        ok += (v == k)
    return ok / len(keys)

# ---------------------------------------------------------------- LOG: logic grid deduction
LOG_CATS = {
    'name': ['Ava', 'Ben', 'Cleo', 'Dev', 'Eli', 'Fay'],
    'pet': ['cat', 'dog', 'parrot', 'rabbit', 'turtle', 'hamster'],
    'drink': ['tea', 'coffee', 'milk', 'juice', 'water', 'cocoa'],
    'city': ['Oslo', 'Lima', 'Pune', 'Kobe', 'Accra', 'Perth'],
    'hobby': ['chess', 'rowing', 'painting', 'baking', 'cycling', 'singing'],
}
LOG_LEVELS = {1: dict(k=4, cats=3), 2: dict(k=4, cats=4), 3: dict(k=5, cats=4)}

def _log_check(clue, sol):
    """sol: dict cat -> list value-at-position. clue tuples evaluated if all cats assigned; returns True/False/None."""
    typ = clue[0]
    def pos(cat, val):
        if cat not in sol:
            return None
        return sol[cat].index(val)
    if typ == 'at':          # ('at', cat, val, p)
        p = pos(clue[1], clue[2]); return None if p is None else p == clue[3]
    if typ in ('same', 'notsame', 'left', 'rightof_imm', 'next', 'before'):
        p1 = pos(clue[1], clue[2]); p2 = pos(clue[3], clue[4])
        if p1 is None or p2 is None:
            return None
        if typ == 'same': return p1 == p2
        if typ == 'notsame': return p1 != p2
        if typ == 'left': return p1 + 1 == p2      # immediately left
        if typ == 'next': return abs(p1 - p2) == 1
        if typ == 'before': return p1 < p2
    if typ == 'end':
        p = pos(clue[1], clue[2]); return None if p is None else p in (0, clue[3] - 1)
    raise ValueError(typ)

def _d(cat, val):
    return val if cat == 'name' else {'pet': f'the {val} owner', 'drink': f'the {val} drinker',
                                     'city': f'the person from {val}', 'hobby': f'the person who likes {val}'}[cat]

def _log_clue_text(c, k):
    t = c[0]
    d = _d
    if t == 'at': return f"{d(c[1], c[2])[0].upper() + d(c[1], c[2])[1:] if c[1]!='name' else c[2]} sits in seat {c[3]+1}."
    if t == 'same': return f"{d(c[1], c[2])[0].upper() + d(c[1], c[2])[1:] if c[1]!='name' else c[2]} is {d(c[3], c[4])}."
    if t == 'notsame': return f"{d(c[1], c[2])[0].upper() + d(c[1], c[2])[1:] if c[1]!='name' else c[2]} is not {d(c[3], c[4])}."
    if t == 'left': return f"{d(c[1], c[2])[0].upper() + d(c[1], c[2])[1:] if c[1]!='name' else c[2]} sits immediately to the left of {d(c[3], c[4])}."
    if t == 'next': return f"{d(c[1], c[2])[0].upper() + d(c[1], c[2])[1:] if c[1]!='name' else c[2]} sits next to {d(c[3], c[4])}."
    if t == 'before': return f"{d(c[1], c[2])[0].upper() + d(c[1], c[2])[1:] if c[1]!='name' else c[2]} sits somewhere to the left of {d(c[3], c[4])}."
    if t == 'end': return f"{d(c[1], c[2])[0].upper() + d(c[1], c[2])[1:] if c[1]!='name' else c[2]} sits at one of the two ends of the row."

def _log_count(cats, vals, k, clues, limit=2):
    perms = list(itertools.permutations(range(k)))
    sols = []
    order = list(cats)
    def rec(i, sol):
        if len(sols) >= limit:
            return
        if i == len(order):
            sols.append({c: list(v) for c, v in sol.items()}); return
        cat = order[i]
        for p in perms:
            sol[cat] = [vals[cat][j] for j in p]
            okk = True
            for cl in clues:
                cs = [cl[1]] + ([cl[3]] if cl[0] in ('same', 'notsame', 'left', 'next', 'before') else [])
                if cat in cs and all(x in sol for x in cs):
                    if not _log_check(cl, sol):
                        okk = False; break
            if okk:
                rec(i + 1, sol)
            del sol[cat]
            if len(sols) >= limit:
                return
    rec(0, {})
    return sols

def _rand_clue(rng, cats, sol, k):
    t = rng.choice(['at', 'same', 'same', 'notsame', 'left', 'next', 'before', 'end'])
    c1 = rng.choice(cats); v1 = rng.choice(sol[c1]); p1 = sol[c1].index(v1)
    if t == 'at':
        return ('at', c1, v1, p1)
    if t == 'end':
        return ('end', c1, v1, k) if p1 in (0, k - 1) else None
    c2 = rng.choice([c for c in cats if c != c1] if t in ('same', 'notsame') else cats)
    if t == 'same':
        return ('same', c1, v1, c2, sol[c2][p1])
    if t == 'notsame':
        v2 = rng.choice([v for v in sol[c2] if sol[c2].index(v) != p1]); return ('notsame', c1, v1, c2, v2)
    if t == 'left':
        return ('left', c1, v1, c2, sol[c2][p1 + 1]) if p1 + 1 < k else None
    if t == 'next':
        ps = [p for p in (p1 - 1, p1 + 1) if 0 <= p < k]; p2 = rng.choice(ps)
        if c2 == c1 and p2 == p1: return None
        return ('next', c1, v1, c2, sol[c2][p2])
    if t == 'before':
        ps = [p for p in range(p1 + 1, k)]
        if not ps: return None
        return ('before', c1, v1, c2, sol[c2][rng.choice(ps)])

def gen_LOG(level, seed, n_q=5):
    rng = random.Random(seed)
    P = LOG_LEVELS[level]; k = P['k']
    cats = ['name'] + rng.sample(['pet', 'drink', 'city', 'hobby'], P['cats'] - 1)
    vals = {c: rng.sample(LOG_CATS[c], k) for c in cats}
    sol = {c: rng.sample(vals[c], k) for c in cats}
    clues = []
    for _ in range(400):
        cl = _rand_clue(rng, cats, sol, k)
        if cl is None or cl in clues:
            continue
        clues.append(cl)
        if len(clues) >= 3 and len(_log_count(cats, vals, k, clues)) == 1:
            break
    # minimise: drop redundant clues
    rng.shuffle(clues)
    i = 0
    while i < len(clues):
        trial = clues[:i] + clues[i + 1:]
        if len(_log_count(cats, vals, k, trial)) == 1:
            clues = trial
        else:
            i += 1
    assert len(_log_count(cats, vals, k, clues)) == 1
    qs = []
    for _ in range(n_q):
        if rng.random() < 0.4:
            c = rng.choice(cats[1:]); v = rng.choice(sol[c]); p = sol[c].index(v)
            qs.append((f"In which seat (1-{k}) does {_d(c, v)} sit?", str(p + 1)))
        else:
            c = rng.choice(cats[1:]); n_ = rng.choice(sol['name']); p = sol['name'].index(n_)
            qs.append((f"What is {n_}'s {c}?", sol[c][p]))
    lines = [f"Logic puzzle. {k} people sit in a row of seats numbered 1 to {k} from left to right. Each person has a different value in each category:"]
    for c in cats:
        lines.append(f"  {c}: {', '.join(sorted(vals[c]))}")
    lines.append("Clues:")
    for j, cl in enumerate(clues):
        lines.append(f"  {j+1}. {_log_clue_text(cl, k)}")
    lines.append("The clues determine a unique arrangement. Answer the questions:")
    for j, (q, a) in enumerate(qs):
        lines.append(f"  q{j+1}. {q}")
    fmt = 'FINAL ANSWER: {"q1": "...", "q2": "...", ...} (seat numbers as digits, other answers as the exact word)'
    return dict(inst='LOG', level=level, seed=seed, shared='\n'.join(lines), private_units=None, fmt=fmt,
                truth=dict(answers=[a for q, a in qs], n_clues=len(clues)))

def score_LOG(item, ans):
    if not isinstance(ans, dict):
        return 0.0
    A = item['truth']['answers']
    return sum(norm(ans.get(f'q{j+1}', '')) == norm(a) for j, a in enumerate(A)) / len(A)

# ---------------------------------------------------------------- EST: count estimation
EST_LEVELS = {1: 250, 2: 500, 3: 900, 4: 1500}

WORDS = ("apple river stone cloud maple tiger orange silver forest window garden candle rocket violin pepper butter "
         "marble lemon carrot bridge mirror pillow rabbit saddle tunnel wagon zebra anchor basket canyon dragon "
         "falcon glacier harbor island jungle kettle ladder magnet needle oyster pocket quartz ribbon spider "
         "thunder umbrella valley walnut yogurt beacon cactus desert engine feather goblet helmet igloo jacket "
         "kitten lantern meadow napkin orchid parrot quiver rubber sunset turnip velvet whistle anvil bucket "
         "cobalt dimple elbow fossil gravel hammer insect jigsaw kernel lizard muffin nectar outlet pebble").split()

def gen_EST(level, seed):
    rng = random.Random(seed)
    L = EST_LEVELS[level]
    items = []
    s = ''.join(rng.choice('abcdefghijklmnopqrstuvwxyz') for _ in range(L))
    ch = rng.choice('aeiorst')
    items.append((f"How many times does the letter '{ch}' occur in this {L}-character string?\n{s}", s.count(ch)))
    nw = L // 6
    ws = [rng.choice(WORDS) for _ in range(nw)]
    ch2 = rng.choice('reaonl')
    items.append((f"In this list of {nw} words, how many words contain the letter '{ch2}' at least once?\n{' '.join(ws)}",
                  sum(ch2 in w for w in ws)))
    nn = L // 4
    xs = [rng.randint(10, 99) for _ in range(nn)]
    thr = rng.randint(30, 70)
    items.append((f"How many of these {nn} numbers are strictly greater than {thr}?\n{' '.join(map(str, xs))}",
                  sum(x > thr for x in xs)))
    ds = ''.join(rng.choice('0123456789') for _ in range(L))
    d = rng.choice('1379')
    items.append((f"How many times does the digit {d} occur in this {L}-digit string?\n{ds}", ds.count(d)))
    shared = ("Estimation task. Give your best numerical estimate for each of the four counts below. Credit decreases "
              "with relative error (score = 1 - |estimate - truth| / truth, floored at 0).\n\n" +
              '\n\n'.join(f"Count {j+1}: {q}" for j, (q, a) in enumerate(items)))
    fmt = 'FINAL ANSWER: {"c1": 12, "c2": 30, "c3": 41, "c4": 7} (integers)'
    return dict(inst='EST', level=level, seed=seed, shared=shared, private_units=None, fmt=fmt,
                truth=dict(answers=[a for q, a in items]))

def score_EST(item, ans):
    if not isinstance(ans, dict):
        return 0.0
    out = []
    for j, a in enumerate(item['truth']['answers']):
        try:
            v = float(str(ans.get(f'c{j+1}')).replace(',', ''))
        except Exception:
            out.append(0.0); continue
        out.append(max(0.0, 1 - abs(v - a) / max(a, 1)))
    return sum(out) / len(out)

# ---------------------------------------------------------------- PLAN: constrained shopping trip
PLAN_LEVELS = {1: 12, 2: 15, 3: 18}
GOODS = ['bread', 'cheese', 'apples', 'rice', 'coffee', 'soap', 'batteries', 'candles', 'notebook', 'pens', 'tape',
         'gloves', 'socks', 'tea', 'honey', 'olive oil', 'flour', 'eggs', 'yogurt', 'matches', 'twine', 'stamps',
         'glue', 'shampoo']
CATS5 = ['food', 'household', 'stationery', 'clothing', 'drinks']

def _plan_problem(rng, n):
    goods = rng.sample(GOODS, n)
    stores = ['North', 'East', 'South', 'West']
    fee = {s: rng.choice([3, 4, 5, 6]) for s in stores}
    items = []
    for g in goods:
        items.append(dict(name=g, price=rng.randint(2, 15), value=rng.randint(1, 20), store=rng.choice(stores),
                          cat=rng.choice(CATS5)))
    budget = int(sum(i['price'] for i in items) * rng.uniform(0.35, 0.45))
    req = rng.sample(CATS5, 2)
    names = [i['name'] for i in items]
    incompat = []
    while len(incompat) < 3:
        a, b = rng.sample(names, 2)
        if (a, b) not in incompat and (b, a) not in incompat:
            incompat.append((a, b))
    maxstores = rng.choice([2, 3])
    best, bestset = -1, None
    idx = {nm: i for i, nm in enumerate(names)}
    for mask in range(1 << n):
        sel = [i for i in range(n) if mask >> i & 1]
        val = _plan_value(items, sel, fee, budget, req, incompat, maxstores, idx)
        if val is not None and val > best:
            best, bestset = val, sel
    return dict(items=items, fee=fee, budget=budget, req=req, incompat=incompat, maxstores=maxstores,
                opt=best, optset=[names[i] for i in (bestset or [])])

def _plan_value(items, sel, fee, budget, req, incompat, maxstores, idx):
    st = {items[i]['store'] for i in sel}
    cost = sum(items[i]['price'] for i in sel) + sum(fee[s] for s in st)
    if cost > budget or len(st) > maxstores:
        return None
    cats = {items[i]['cat'] for i in sel}
    if not all(r in cats for r in req):
        return None
    ss = {items[i]['name'] for i in sel}
    for a, b in incompat:
        if a in ss and b in ss:
            return None
    return sum(items[i]['value'] for i in sel)

def gen_PLAN(level, seed):
    rng = random.Random(seed)
    probs = []
    while len(probs) < 2:
        p = _plan_problem(rng, PLAN_LEVELS[level])
        if p['opt'] > 0 and len(p['optset']) >= 2:
            probs.append(p)
    txt = ["Planning task (shopping trip). For each of the two trips, choose which items to buy to maximise the total "
           "value points, subject to ALL rules: total cost = item prices + a one-off visiting fee for every store you buy from "
           "must not exceed the budget; you may visit at most the stated number of stores; you must buy at least one item from "
           "each required category; you may not buy both items of an incompatible pair. A plan that breaks any rule scores 0; "
           "otherwise the score is its value divided by the best possible value."]
    for j, p in enumerate(probs):
        txt.append(f"\nTrip {j+1}: budget {p['budget']}; at most {p['maxstores']} stores; required categories: "
                   f"{', '.join(p['req'])}; store visiting fees: " + ', '.join(f"{s} {f}" for s, f in p['fee'].items()) +
                   "; incompatible pairs: " + '; '.join(f"{a} & {b}" for a, b in p['incompat']) + ".\n  Items (name: price, value, store, category):")
        for i in p['items']:
            txt.append(f"  - {i['name']}: price {i['price']}, value {i['value']}, store {i['store']}, {i['cat']}")
    fmt = 'FINAL ANSWER: {"t1": ["item", "item", ...], "t2": ["item", ...]} (exact item names)'
    return dict(inst='PLAN', level=level, seed=seed, shared='\n'.join(txt), private_units=None, fmt=fmt,
                truth=dict(problems=probs))

def score_PLAN(item, ans):
    if not isinstance(ans, dict):
        return 0.0
    out = []
    for j, p in enumerate(item['truth']['problems']):
        lst = ans.get(f't{j+1}', [])
        if not isinstance(lst, list):
            out.append(0.0); continue
        names = [i['name'] for i in p['items']]
        nmap = {norm(n): k for k, n in enumerate(names)}
        sel = []
        bad = False
        for x in lst:
            k = nmap.get(norm(x))
            if k is None:
                bad = True; break
            if k not in sel:
                sel.append(k)
        if bad:
            out.append(0.0); continue
        v = _plan_value(p['items'], sel, p['fee'], p['budget'], p['req'], [tuple(x) for x in p['incompat']], p['maxstores'], None)
        out.append(0.0 if v is None else v / p['opt'])
    return sum(out) / len(out)

# ---------------------------------------------------------------- NEG: integrative negotiation, distributed payoffs
NEG_LEVELS = {1: dict(I=4, O=3, R=0.4, X=0), 2: dict(I=5, O=4, R=0.4, X=0), 3: dict(I=6, O=4, R=0.4, X=0),
              4: dict(I=6, O=4, R=0.6, X=2), 5: dict(I=7, O=4, R=0.65, X=3)}
ISSUES = ['start date', 'budget share', 'office location', 'team size', 'reporting line', 'tool choice', 'bonus scheme']
STAKE = ['Finance', 'Operations', 'Research', 'Marketing']

def gen_NEG(level, seed):
    rng = random.Random(seed)
    P = NEG_LEVELS[level]; I, O = P['I'], P['O']
    issues = rng.sample(ISSUES, I)
    optnames = [[f"{iss[:3].upper()}-{o+1}" for o in range(O)] for iss in issues]
    pay = {}
    for s in STAKE:
        w = [rng.choice([1, 2, 3, 5, 8]) for _ in range(I)]
        tab = []
        for i in range(I):
            base = rng.sample(range(O), O)          # random preference order
            tab.append([w[i] * base[o] for o in range(O)])
        pay[s] = tab
    # make one issue distributive (opposed) between two stakeholders
    s1, s2 = rng.sample(STAKE, 2); di = rng.randrange(I)
    pay[s2][di] = list(reversed(pay[s1][di]))
    pk = list(itertools.product(range(O), repeat=I))
    tot = {s: [sum(pay[s][i][p[i]] for i in range(I)) for p in pk] for s in STAKE}
    maxs = {s: max(tot[s]) for s in STAKE}
    res = {s: int(round(P['R'] * maxs[s])) for s in STAKE}
    incompat = []
    while len(incompat) < P['X']:
        i1, i2 = rng.sample(range(I), 2)
        pair = (i1, rng.randrange(O), i2, rng.randrange(O))
        if pair not in incompat:
            incompat.append(pair)
    def allowed(p):
        return all(not (p[a] == oa and p[b] == ob) for a, oa, b, ob in incompat)
    feas = [j for j in range(len(pk)) if all(tot[s][j] >= res[s] for s in STAKE) and allowed(pk[j])]
    if P['X'] > 0:
        uj = max(range(len(pk)), key=lambda j: sum(tot[s][j] for s in STAKE))
        if uj in feas:     # unconstrained joint optimum must be infeasible at hard levels
            return gen_NEG(level, seed + 100003)
    if len(feas) < 5:
        return gen_NEG(level, seed + 100003)
    joint = [sum(tot[s][j] for s in STAKE) for j in range(len(pk))]
    best = max(feas, key=lambda j: joint[j])
    fj = sorted(joint[j] for j in feas)
    jmax = fj[-1]; jmed = fj[len(fj) // 2]
    units = []
    for s in STAKE:
        lines = [f"Private payoff table of stakeholder {s} (minimum acceptable total for {s}: {res[s]} points):"]
        for i in range(I):
            lines.append(f"  {issues[i]}: " + ', '.join(f"{optnames[i][o]} = {pay[s][i][o]}" for o in range(O)))
        units.append('\n'.join(lines))
    shared = (f"Negotiation task. Your organisation must agree one option for each of {I} issues: " +
              '; '.join(f"{issues[i]} ({', '.join(optnames[i])})" for i in range(I)) +
              ". Four stakeholders (Finance, Operations, Research, Marketing) each score every option privately. "
              "The team's goal is the package with the highest TOTAL points summed over all four stakeholders, "
              "subject to every stakeholder receiving at least their minimum acceptable total. A package that leaves any "
              "stakeholder below their minimum scores 0; otherwise credit rises from 0 (a median acceptable package) to 1 "
              "(the best acceptable package). Payoff tables are private: each table is known only to the member(s) who hold it." +
              ("" if not incompat else " Some option combinations are not allowed: " + '; '.join(
                  f"{optnames[a][oa]} cannot be combined with {optnames[b][ob]}" for a, oa, b, ob in incompat) +
               " (a package using a forbidden combination scores 0)."))
    fmt = 'FINAL ANSWER: {"' + issues[0] + '": "' + optnames[0][0] + '", ...} (one option code per issue)'
    return dict(inst='NEG', level=level, seed=seed, shared=shared, private_units=units, fmt=fmt,
                truth=dict(issues=issues, optnames=optnames, pay=pay, res=res, jmax=jmax, jmed=jmed,
                           best={issues[i]: optnames[i][pk[best][i]] for i in range(I)}, n_feasible=len(feas), incompat=incompat))

def score_NEG(item, ans):
    if not isinstance(ans, dict):
        return 0.0
    t = item['truth']; I = len(t['issues'])
    amap = {norm(k): v for k, v in ans.items()}
    pick = []
    for i, iss in enumerate(t['issues']):
        v = amap.get(norm(iss))
        if v is None:
            return 0.0
        codes = [norm(o) for o in t['optnames'][i]]
        if norm(v) not in codes:
            return 0.0
        pick.append(codes.index(norm(v)))
    for a, oa, b, ob in t.get('incompat', []):
        if pick[a] == oa and pick[b] == ob:
            return 0.0
    tots = {s: sum(t['pay'][s][i][pick[i]] for i in range(I)) for s in t['pay']}
    if any(tots[s] < t['res'][s] for s in tots):
        return 0.0
    J = sum(tots.values())
    if t['jmax'] == t['jmed']:
        return 1.0
    return float(min(1.0, max(0.0, (J - t['jmed']) / (t['jmax'] - t['jmed']))))

# ---------------------------------------------------------------- CRIT: distributed meeting scheduling
CRIT_LEVELS = {1: dict(M=7, S=5, X=14), 2: dict(M=9, S=6, X=20), 3: dict(M=11, S=6, X=26)}
PEOPLE = ['Kai', 'Lena', 'Omar', 'Priya', 'Rui', 'Sana', 'Tom', 'Uma', 'Vic', 'Wen']
SLOTNAMES = ['Mon 09:00', 'Mon 11:00', 'Mon 14:00', 'Tue 09:00', 'Tue 11:00', 'Tue 14:00']

def gen_CRIT(level, seed):
    rng = random.Random(seed)
    P = CRIT_LEVELS[level]; M, S, X = P['M'], P['S'], P['X']
    rooms = {'Atlas': dict(cap=8, projector=True), 'Birch': dict(cap=4, projector=False)}
    people = rng.sample(PEOPLE, 8)
    slots = SLOTNAMES[:S]
    # planted schedule: assign meetings to (slot, room) cells, no person double-booked
    for _ in range(2000):
        cells = rng.sample([(s, r) for s in range(S) for r in rooms], M)
        meetings = []
        busy = {s: set() for s in range(S)}
        ok = True
        for m, (s, r) in enumerate(cells):
            size = rng.randint(2, rooms[r]['cap'] if rooms[r]['cap'] < 5 else 5)
            free = [p for p in people if p not in busy[s]]
            if len(free) < size:
                ok = False; break
            att = rng.sample(free, size)
            busy[s].update(att)
            meetings.append(dict(name=f"M{m+1}", att=sorted(att), slot=s, room=r))
        if ok:
            break
    cons = []
    tries = 0
    while len(cons) < X and tries < 5000:
        tries += 1
        t = rng.choice(['unavail', 'unavail', 'before', 'projector', 'notslot', 'sameday'])
        if t == 'unavail':
            p = rng.choice(people); s = rng.randrange(S)
            if any(p in m['att'] and m['slot'] == s for m in meetings): continue
            c = ('unavail', p, s); txt = f"{p} is unavailable at {slots[s]}."
        elif t == 'before':
            a, b = rng.sample(meetings, 2)
            if not a['slot'] < b['slot']: continue
            c = ('before', a['name'], b['name']); txt = f"{a['name']} must take place in an earlier slot than {b['name']}."
        elif t == 'projector':
            m = rng.choice(meetings)
            if m['room'] != 'Atlas': continue
            c = ('projector', m['name']); txt = f"{m['name']} needs a projector."
        elif t == 'notslot':
            m = rng.choice(meetings); s = rng.randrange(S)
            if m['slot'] == s: continue
            c = ('notslot', m['name'], s); txt = f"{m['name']} cannot be held at {slots[s]}."
        else:
            a, b = rng.sample(meetings, 2)
            if (a['slot'] < 3) != (b['slot'] < 3) or S <= 3: continue
            c = ('sameday', a['name'], b['name']); txt = f"{a['name']} and {b['name']} must be on the same day."
        if c in [x[0] for x in cons]: continue
        cons.append((c, txt))
    rng.shuffle(cons)
    shared = (f"Scheduling task. Schedule {M} meetings into time slots ({', '.join(slots)}) and rooms "
              f"(Atlas: capacity 8, has a projector; Birch: capacity 4, no projector). Each meeting occupies one slot in one room. "
              "Hard rules known to everyone: a room hosts at most one meeting per slot; a person cannot attend two meetings in the same slot; "
              "a meeting's attendees must fit the room capacity. Meetings and attendees:\n" +
              '\n'.join(f"  {m['name']}: {', '.join(m['att'])}" for m in meetings) +
              "\nAdditional scheduling constraints exist and are held privately by team members. Your score is the fraction of all "
              "rules and constraints (hard rules checked per meeting, plus every additional constraint) that your schedule satisfies.")
    units = [txt for c, txt in cons]
    fmt = 'FINAL ANSWER: {"M1": ["Mon 09:00", "Atlas"], "M2": ["Tue 11:00", "Birch"], ...} (every meeting)'
    return dict(inst='CRIT', level=level, seed=seed, shared=shared, private_units=units, fmt=fmt,
                truth=dict(meetings=[{k: v for k, v in m.items()} for m in meetings], cons=[list(c) for c, t in cons],
                           slots=slots, rooms=rooms))

def score_CRIT(item, ans):
    t = item['truth']
    if not isinstance(ans, dict):
        return 0.0
    slots = [norm(s) for s in t['slots']]; rooms = {norm(r): r for r in t['rooms']}
    sched = {}
    for m in t['meetings']:
        v = ans.get(m['name'])
        if isinstance(v, list) and len(v) >= 2 and norm(v[0]) in slots and norm(v[1]) in rooms:
            sched[m['name']] = (slots.index(norm(v[0])), rooms[norm(v[1])])
    att = {m['name']: m['att'] for m in t['meetings']}
    total = 0; ok = 0
    # hard rules, one check per meeting: scheduled, room free, attendees free, capacity
    for m in t['meetings']:
        nm = m['name']; total += 1
        if nm not in sched:
            continue
        s, r = sched[nm]
        clash_room = any(o != nm and sched[o] == (s, r) for o in sched)
        clash_people = any(o != nm and sched[o][0] == s and set(att[o]) & set(att[nm]) for o in sched)
        cap = len(att[nm]) <= t['rooms'][r]['cap']
        ok += (not clash_room) and (not clash_people) and cap
    for c in t['cons']:
        total += 1; typ = c[0]
        if typ == 'unavail':
            p, s = c[1], c[2]
            ok += all(not (p in att[nm] and sched[nm][0] == s) for nm in sched) and \
                  all(nm in sched for nm in att if p in att[nm])
        elif typ == 'before':
            ok += c[1] in sched and c[2] in sched and sched[c[1]][0] < sched[c[2]][0]
        elif typ == 'projector':
            ok += c[1] in sched and t['rooms'][sched[c[1]][1]]['projector']
        elif typ == 'notslot':
            ok += c[1] in sched and sched[c[1]][0] != c[2]
        elif typ == 'sameday':
            ok += c[1] in sched and c[2] in sched and (sched[c[1]][0] < 3) == (sched[c[2]][0] < 3)
    return ok / total

# ---------------------------------------------------------------- TOM: higher-order false belief (individual)
TOM_LEVELS = {1: dict(A=3, E=8), 2: dict(A=4, E=12), 3: dict(A=5, E=16), 4: dict(A=6, E=22)}
TOM_NAMES = ['Ada', 'Bo', 'Cy', 'Di', 'Ed', 'Flo']
CONTAINERS = ['blue box', 'red basket', 'green drawer', 'wooden chest', 'paper bag']

def gen_TOM(level, seed, n_q=8):
    master = random.Random(seed)
    P = TOM_LEVELS[level]
    for attempt in range(500):
        rng = random.Random(master.randrange(10**9))
        agents = rng.sample(TOM_NAMES, P['A'])
        cont = rng.sample(CONTAINERS, 4)
        present = set(agents)
        loc = rng.choice(cont)
        events = [('start', loc, frozenset(present))]
        lines = [f"{', '.join(agents)} are in a room. There is a marble in the {loc}."]
        while len(events) < P['E']:
            r = rng.random()
            if r < 0.33 and len(present) > 1:
                a = rng.choice(sorted(present)); present.discard(a)
                lines.append(f"{a} leaves the room."); events.append(('leave', a, frozenset(present)))
            elif r < 0.55 and len(present) < len(agents):
                a = rng.choice([x for x in agents if x not in present]); present.add(a)
                lines.append(f"{a} enters the room."); events.append(('enter', a, frozenset(present)))
            elif present:
                a = rng.choice(sorted(present)); new = rng.choice([c for c in cont if c != loc]); loc = new
                lines.append(f"{a} moves the marble to the {new}."); events.append(('move', new, frozenset(present)))
        moves = [(e[1], e[2]) for e in events if e[0] in ('start', 'move')]
        reality = moves[-1][0]
        def belief(chain):
            for l, wit in reversed(moves):
                if all(a in wit for a in chain):
                    return l
            return moves[0][0]
        qs = []
        for o in [1, 1, 2, 2, 3, 3, 4, 4]:
            cands = []
            for _ in range(60):
                chain = [rng.choice(agents)]
                while len(chain) < o:
                    chain.append(rng.choice([a for a in agents if a != chain[-1]]))
                if tuple(chain) not in [tuple(q[3]) for q in qs] and tuple(chain) not in [tuple(c) for c in cands]:
                    cands.append(chain)
            # prefer false-belief answers (differ from reality) for one question per order
            fb = [ch for ch in cands if belief(ch) != reality]
            tb = [ch for ch in cands if belief(ch) == reality]
            want_false = (len([q for q in qs if q[2] == o]) == 0)
            pool = (fb if want_false and fb else (tb if tb else fb)) or cands
            chain = rng.choice(pool)
            if o == 1:
                q = f"Where does {chain[0]} think the marble is?"
            else:
                q = f"Where does {chain[0]} think " + " thinks ".join(chain[1:]) + " thinks the marble is?"
            qs.append((q, belief(chain), o, chain))
        answers = [q[1] for q in qs]
        nfalse = sum(a != reality for a in answers)
        if len(set(answers)) >= 3 and nfalse >= 4:
            break
    shared = ("Theory-of-mind task. Read the story. Everyone in the room sees every action that happens in the room and sees who "
              "enters and leaves; people outside the room see nothing. Nobody communicates. Answer each question with the container name.\n\n"
              "Story: " + ' '.join(lines) + "\n\nQuestions:\n" + '\n'.join(f"  q{j+1}. {q[0]}" for j, q in enumerate(qs)))
    fmt = 'FINAL ANSWER: {"q1": "blue box", ...}'
    return dict(inst='TOM', level=level, seed=seed, shared=shared, private_units=None, fmt=fmt,
                truth=dict(answers=answers, orders=[q[2] for q in qs], reality=reality, n_false=nfalse))

def score_TOM(item, ans):
    if not isinstance(ans, dict):
        return 0.0
    A = item['truth']['answers']
    nouns = [c.split()[-1] for c in CONTAINERS]
    def m(v, a):
        v = str(v).lower(); 
        if norm(a) in norm(v):
            return True
        hits = [n for n in nouns if n in v]
        return hits == [a.split()[-1]]
    return sum(m(ans.get(f'q{j+1}', ''), a) for j, a in enumerate(A)) / len(A)

GEN = dict(GEN=gen_GEN, MAT=gen_MAT, LOG=gen_LOG, EST=gen_EST, PLAN=gen_PLAN, NEG=gen_NEG, CRIT=gen_CRIT, TOM=gen_TOM)
SCORE = dict(GEN=score_GEN, MAT=score_MAT, LOG=score_LOG, EST=score_EST, PLAN=score_PLAN, NEG=score_NEG, CRIT=score_CRIT, TOM=score_TOM)
BATTERY = ['GEN', 'MAT', 'LOG', 'EST', 'PLAN', 'NEG']

def score(item, text):
    ans = extract_json(text)
    return SCORE[item['inst']](item, ans), ans is not None
