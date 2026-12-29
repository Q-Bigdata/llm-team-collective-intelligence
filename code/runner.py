# Episode runner for LLM-team collective-intelligence experiment.
# Executed inside a python kernel that provides `host` (host.llm). Usage:
#   exec(open(RUNNER).read()); run_episodes(items_path, spec_path, out_path)
# Every episode is resumable: finished episodes are appended to out_path (JSONL) and skipped on restart.
import json, os, random, re, time, hashlib

PERSONAS = {
    'P1': "Your working style: you are a meticulous verifier who double-checks every step and every number before accepting it.",
    'P2': "Your working style: you are a fast, intuitive generator of ideas who quickly proposes many candidate answers.",
    'P3': "Your working style: you are a systematic planner who breaks every problem into explicit sub-steps and works through them in order.",
    'P4': "Your working style: you are a constructive sceptic who looks for errors and counterexamples in proposed answers.",
    'P5': "Your working style: you are an integrator who combines partial results and different viewpoints into one coherent answer.",
    'P6': "Your working style: you are a quantitative thinker who prefers counting, calculating and estimating explicitly.",
    'P7': "Your working style: you are a consensus builder who makes sure every member's information and view is heard and used.",
    'P8': "Your working style: you are a lateral thinker who looks for unusual shortcuts and alternative interpretations.",
    'N': "",
}
NAMES = ['Agent A', 'Agent B', 'Agent C', 'Agent D', 'Agent E']
MAXTOK = dict(turn=500, final=1000, solo=1500, finalize=700)
FINALIZE_MSG = ('You have reached the length limit. Reply now with only one line: FINAL ANSWER: followed by the JSON object '
                'in the required format.')

def _partition(units, n):
    parts = [[] for _ in range(n)]
    for i, u in enumerate(units):
        parts[i % n].append(u)
    return parts

def _sys_member(name, names, persona):
    others = ', '.join(x for x in names if x != name)
    p = PERSONAS[persona]
    return (f"You are {name}, one of {len(names)} members of a problem-solving team (the others are {others}). "
            f"The team collaborates by exchanging short written messages and is scored only on its final answer. "
            f"{p} Be concise, concrete and accurate.").replace('  ', ' ')

def _sys_solo(persona):
    return (f"You are a problem solver working alone. {PERSONAS[persona]} Be concise, concrete and accurate.").replace('  ', ' ')

def _protocol_desc(proto, names, T):
    if proto == 'RR':
        return (f"Members speak once each in the fixed order {', '.join(names)}; then {names[0]} reads the whole discussion "
                f"and submits the team's final answer.")
    if proto == 'FREE':
        return (f"Open discussion: whoever is speaking chooses who speaks next. There are {T} turns in total; whoever speaks "
                f"the last turn submits the team's final answer.")
    if proto == 'MGR':
        return (f"{names[0]} is the coordinator. The coordinator first writes instructions to the other members; each other member "
                f"replies privately to the coordinator (members do not see each other's replies); the coordinator then submits "
                f"the team's final answer.")

INSTR = dict(
    turn="Write your contribution in at most 200 words: share any private information that matters, propose or check partial "
         "answers, and build on what others have said. Do not submit the final answer yet.",
    free_next="\nStart your message with a first line of the form NEXT: <member name>, naming a different member who should speak after you; then write your contribution.",
    final="You are submitting the team's final answer. You may reason briefly first (at most 200 words), then end with a line "
          "beginning FINAL ANSWER: followed by the JSON object in the required format.",
    mgr_first="Write instructions to the other members in at most 200 words: assign each member a specific part of the work and "
              "ask them to report any private information that matters. Do not submit the final answer yet.",
    worker="Reply to the coordinator in at most 200 words with your results and any private information that matters.",
    solo="Solve the task on your own. Reason efficiently (at most about 400 words), then end with a line beginning FINAL ANSWER: "
         "followed by the JSON object in the required format.",
)

def _member_prompt(item, private, proto_desc, transcript, instr):
    priv = '\n\n'.join(private) if private else 'none'
    tr = '\n\n'.join(f"[{who}]: {msg}" for who, msg in transcript) if transcript else '(no messages yet)'
    return (f"TASK (shared with all members):\n{item['shared']}\n\nYOUR PRIVATE INFORMATION (only you can see this):\n{priv}\n\n"
            f"Required format of the team's final answer:\n{item['fmt']}\n\nPROTOCOL: {proto_desc}\n\n"
            f"DISCUSSION SO FAR:\n{tr}\n\nYOUR TURN: {instr}")

def _solo_prompt(item):
    priv = ''
    if item.get('private_units'):
        priv = '\n\nINFORMATION:\n' + '\n\n'.join(item['private_units'])
    return f"TASK:\n{item['shared']}{priv}\n\nRequired format of the final answer:\n{item['fmt']}\n\n{INSTR['solo']}"

def _parse_next(text, names, me):
    m = None
    for line in (text or '').strip().splitlines():
        if 'NEXT' in line.upper():
            m = line; break
    if m:
        for nm in names:
            if nm.lower() in m.lower() and nm != me:
                return nm
        mm = re.search(r'NEXT\s*:\s*(?:Agent\s*)?([A-E])\b', m, re.I)
        if mm:
            nm = 'Agent ' + mm.group(1).upper()
            if nm in names and nm != me:
                return nm
    return None

class Episode:
    """State machine for one solo or team episode on one item."""
    def __init__(self, spec, item):
        self.spec = spec; self.item = item; self.calls = []; self.done = False; self.final_text = None
        self.rng = random.Random(int(hashlib.md5(spec['eid'].encode()).hexdigest()[:8], 16))
        self.transcript = []    # (name, text)
        if spec['kind'] == 'solo':
            self.n = 1
        else:
            self.n = len(spec['models']); self.names = NAMES[:self.n]
            units = item.get('private_units') or []
            self.private = _partition(units, self.n) if units else [[] for _ in range(self.n)]
            self.T = self.n + 1
            self.pdesc = _protocol_desc(spec['protocol'], self.names, self.T)
            self.turn = 0
            self.next_speaker = None
            self.mgr_replies = {}

    def _req(self, member, prompt, system, maxtok, tag):
        model = self.spec['models'][member] if self.spec['kind'] == 'team' else self.spec['model']
        return dict(member=member, tag=tag, req=dict(prompt=prompt, system=system, model=model, max_tokens=maxtok,
                                                      temperature=1.0, thinking={"type": "disabled"}))

    def pending(self):
        """Return list of request wrappers needed for the next step (empty if done)."""
        if self.done:
            return []
        sp = self.spec
        if sp['kind'] == 'solo':
            return [self._req(0, _solo_prompt(self.item), _sys_solo(sp['persona']), MAXTOK['solo'], 'solo')]
        proto = sp['protocol']; pers = sp['personas']; nm = self.names
        if proto == 'RR':
            if self.turn < self.n:
                i = self.turn
                p = _member_prompt(self.item, self.private[i], self.pdesc, self.transcript, INSTR['turn'])
                return [self._req(i, p, _sys_member(nm[i], nm, pers[i]), MAXTOK['turn'], f'turn{self.turn}')]
            p = _member_prompt(self.item, self.private[0], self.pdesc, self.transcript, INSTR['final'])
            return [self._req(0, p, _sys_member(nm[0], nm, pers[0]), MAXTOK['final'], 'final')]
        if proto == 'FREE':
            if self.turn == 0:
                self.next_speaker = self.rng.randrange(self.n)
            i = self.next_speaker
            if self.turn < self.T - 1:
                p = _member_prompt(self.item, self.private[i], self.pdesc, self.transcript, INSTR['turn'] + INSTR['free_next'])
                return [self._req(i, p, _sys_member(nm[i], nm, pers[i]), MAXTOK['turn'], f'turn{self.turn}')]
            p = _member_prompt(self.item, self.private[i], self.pdesc, self.transcript, INSTR['final'])
            return [self._req(i, p, _sys_member(nm[i], nm, pers[i]), MAXTOK['final'], 'final')]
        if proto == 'MGR':
            if self.turn == 0:
                p = _member_prompt(self.item, self.private[0], self.pdesc, [], INSTR['mgr_first'])
                return [self._req(0, p, _sys_member(nm[0], nm, pers[0]), MAXTOK['turn'], 'mgr_first')]
            if self.turn == 1:
                out = []
                for i in range(1, self.n):
                    p = _member_prompt(self.item, self.private[i], self.pdesc, self.transcript[:1], INSTR['worker'])
                    out.append(self._req(i, p, _sys_member(nm[i], nm, pers[i]), MAXTOK['turn'], f'worker{i}'))
                return out
            p = _member_prompt(self.item, self.private[0], self.pdesc, self.transcript, INSTR['final'])
            return [self._req(0, p, _sys_member(nm[0], nm, pers[0]), MAXTOK['final'], 'final')]

    def advance(self, wrapped, results):
        """Consume results for the requests returned by pending()."""
        for w, r in zip(wrapped, results):
            self.calls.append(dict(member=w['member'], tag=w['tag'], model=w['req']['model'], text=r.get('text'),
                                   usage=r.get('usage'), stop=r.get('stop_reason'), err=r.get('error')))
            if r.get('finalize'):
                f = r['finalize']
                self.calls.append(dict(member=w['member'], tag='finalize', model=w['req']['model'], text=f.get('text'),
                                       usage=f.get('usage'), stop=f.get('stop_reason'), err=f.get('error')))
                r['text'] = (r.get('text') or '') + '\n' + (f.get('text') or '')
        sp = self.spec
        if sp['kind'] == 'solo':
            self.final_text = results[0].get('text'); self.done = True; return
        nm = self.names
        if sp['protocol'] == 'MGR' and self.turn == 1:
            for w, r in zip(wrapped, results):
                self.transcript.append((nm[w['member']] + ' (reply to coordinator)', r.get('text') or ''))
            self.turn += 1; return
        w, r = wrapped[0], results[0]
        txt = r.get('text') or ''
        if w['tag'] == 'final':
            self.final_text = txt; self.done = True; return
        if sp['protocol'] == 'MGR':
            self.transcript.append((nm[0] + ' (coordinator)', txt))
        else:
            self.transcript.append((nm[w['member']], txt))
        if sp['protocol'] == 'FREE':
            me = nm[w['member']]
            nx = _parse_next(txt, nm, me)
            self.calls[-1]['next_parsed'] = nx
            if nx is None:
                nx = self.rng.choice([x for x in nm if x != me])
            self.next_speaker = nm.index(nx)
        self.turn += 1

    def record(self):
        return dict(spec=self.spec, item_id=self.item['iid'], calls=self.calls, final_text=self.final_text,
                    done=self.done)

def _extract_json(text):
    idx = text.upper().rfind('FINAL ANSWER')
    seg = text[idx:] if idx >= 0 else text
    start = seg.find('{')
    if start < 0:
        return None
    depth = 0
    for i in range(start, len(seg)):
        if seg[i] == '{': depth += 1
        elif seg[i] == '}':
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

def _tok(u):
    if not u:
        return 0
    return sum(int(u.get(k) or 0) for k in ('input_tokens', 'cache_read_input_tokens', 'cache_creation_input_tokens', 'output_tokens'))

def run_episodes(items_path, spec_path, out_path, wave=40, max_conc=32, max_retries=4, token_stop=1_900_000, verbose=True):
    """Run all episodes in spec_path (JSONL of specs) not yet present in out_path. Returns summary dict."""
    items = {it['iid']: it for it in json.load(open(items_path, encoding='utf-8'))}
    specs = [json.loads(l) for l in open(spec_path, encoding='utf-8') if l.strip()]
    done_ids = set()
    if os.path.exists(out_path):
        for l in open(out_path, encoding='utf-8'):
            try:
                d = json.loads(l)
                if d.get('done'):
                    done_ids.add(d['spec']['eid'])
            except Exception:
                pass
    todo = [s for s in specs if s['eid'] not in done_ids]
    used = 0; ncalls = 0; t0 = time.time(); nerr = 0
    if verbose:
        print(f"{len(specs)} specs, {len(done_ids)} already done, {len(todo)} to run", flush=True)
    for w0 in range(0, len(todo), wave):
        eps = [Episode(s, items[s['iid']]) for s in todo[w0:w0 + wave]]
        while True:
            batch = []   # (episode, wrapped list)
            for e in eps:
                p = e.pending()
                if p:
                    batch.append((e, p))
            if not batch:
                break
            flat = [w for e, p in batch for w in p]
            results = [None] * len(flat)
            pend = list(range(len(flat)))
            for attempt in range(max_retries):
                if not pend:
                    break
                res = host.llm([flat[i]['req'] for i in pend], max_concurrency=max_conc)
                still = []
                for i, r in zip(pend, res):
                    if 'error' in r:
                        still.append(i); results[i] = r
                        el = str(r.get('error', '')).lower()
                        if 'ceiling' in el or 'usage limit' in el or 'usage window' in el:
                            raise RuntimeError('PAUSE_LIMIT: ' + str(r['error'])[:300])
                    else:
                        results[i] = r; used += _tok(r.get('usage')); ncalls += 1
                pend = still
                if pend:
                    time.sleep(5 * (attempt + 1))
            nerr += len(pend)
            # finalize truncated solo/final answers that lack a FINAL ANSWER line
            fin = [i for i, w in enumerate(flat) if w['tag'] in ('solo', 'final') and results[i] and 'error' not in results[i]
                   and results[i].get('stop_reason') == 'max_tokens' and _extract_json(results[i].get('text') or '') is None]
            if fin:
                freqs = []
                for i in fin:
                    q = flat[i]['req']
                    freqs.append(dict(messages=[{'role': 'user', 'content': q['prompt']},
                                                {'role': 'assistant', 'content': (results[i].get('text') or '').rstrip() or '...'},
                                                {'role': 'user', 'content': FINALIZE_MSG}],
                                      system=q['system'], model=q['model'], max_tokens=MAXTOK['finalize'],
                                      temperature=1.0, thinking={'type': 'disabled'}))
                for attempt in range(3):
                    fres = host.llm(freqs, max_concurrency=max_conc)
                    if not any('error' in r for r in fres):
                        break
                    time.sleep(5)
                for i, r in zip(fin, fres):
                    el = str(r.get('error', '')).lower()
                    if 'ceiling' in el or 'usage limit' in el or 'usage window' in el:
                        raise RuntimeError('PAUSE_LIMIT: ' + str(r['error'])[:300])
                    results[i]['finalize'] = r
                    if 'error' not in r:
                        used += _tok(r.get('usage')); ncalls += 1
            k = 0
            for e, p in batch:
                e.advance(p, results[k:k + len(p)]); k += len(p)
        with open(out_path, 'a', encoding='utf-8') as f:
            for e in eps:
                f.write(json.dumps(e.record()) + '\n')
        if verbose:
            print(f"wave {w0//wave+1}: {min(w0+wave, len(todo))}/{len(todo)} episodes, calls={ncalls}, tokens={used:,}, "
                  f"errors={nerr}, {time.time()-t0:.0f}s", flush=True)
        if used > token_stop:
            print('token_stop reached; stopping early (resumable)', flush=True)
            break
    return dict(calls=ncalls, tokens=used, errors=nerr, seconds=round(time.time() - t0))
