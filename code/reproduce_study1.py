"""End-to-end offline statistical reproduction for Study 1.

Reads raw transcripts, generated items, team definitions, and pilot records from `data/`
and reproduces all Study 1 scores, derived tables, and statistical results in `outputs/study1/`.

Usage:
    python code/reproduce_study1.py [--data data] [--out outputs/study1]
"""
import argparse
import collections
import csv
import itertools
import json
import math
import random
import re
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import optimize, stats
from scipy.stats import ncx2
import statsmodels.api as sm
import statsmodels.formula.api as smf

warnings.filterwarnings("ignore")

CODE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(CODE_DIR))
from battery import BATTERY, SCORE, extract_json, norm, score as score_episode_text  # noqa: E402

TASKS = list(BATTERY)  # ['GEN', 'MAT', 'LOG', 'EST', 'PLAN', 'NEG']
COMMON = ["GEN", "MAT", "LOG", "EST", "PLAN"]
MODELS = [
    "claude-haiku-4-5-20251001",
    "claude-opus-4-5-20251101",
    "claude-opus-4-6",
    "claude-sonnet-4-6",
    "claude-haiku-5-5",
    "claude-sonnet-5",
]
MLAB = {
    "claude-haiku-4-5-20251001": "Haiku 4.5",
    "claude-opus-4-5-20251101": "Opus 4.5",
    "claude-opus-4-6": "Opus 4.6",
    "claude-sonnet-4-6": "Sonnet 4.6",
    "claude-haiku-5-5": "Haiku 5.5",
    "claude-sonnet-5": "Sonnet 5",
}


# ------------------------------------------------------------------ helpers
def gini(x):
    x = np.sort(np.asarray(x, float))
    n = len(x)
    if n == 0 or x.sum() == 0:
        return 0.0
    return float((2 * np.arange(1, n + 1) - n - 1).dot(x) / (n * x.sum()))


def tok_counts(usage):
    if not usage:
        return 0, 0
    tot = sum(
        int(usage.get(k) or 0)
        for k in ("input_tokens", "cache_read_input_tokens", "cache_creation_input_tokens", "output_tokens")
    )
    return tot, int(usage.get("output_tokens") or 0)


def corr(X):
    return np.corrcoef(np.asarray(X, float), rowvar=False)


def eigs(X):
    return np.sort(np.linalg.eigvalsh(corr(X)))[::-1]


def eig_share(X):
    e = eigs(X)
    return e, e[0] / len(e)


def zstd(v):
    v = np.asarray(v, float)
    return (v - v.mean()) / v.std(ddof=1)


def ml_fa(Rm, k):
    p = Rm.shape[0]

    def fn(psi):
        s = 1 / np.sqrt(psi)
        e = np.sort(np.linalg.eigvalsh(Rm * s[:, None] * s[None, :]))[::-1][k:]
        return np.sum(e - np.log(e) - 1)

    start = (1 - 0.5 * k / p) / np.diag(np.linalg.inv(Rm))
    res = optimize.minimize(fn, np.clip(start, 0.01, 0.995), method="L-BFGS-B", bounds=[(0.005, 1.0)] * p)
    psi = res.x
    s = 1 / np.sqrt(psi)
    e, V = np.linalg.eigh(Rm * s[:, None] * s[None, :])
    idx = np.argsort(e)[::-1][:k]
    L = np.sqrt(psi)[:, None] * V[:, idx] * np.sqrt(np.maximum(e[idx] - 1, 0))[None, :]
    if L[:, 0].sum() < 0:
        L[:, 0] *= -1
    return L, psi


def fa_fit(Rm, L, psi, n):
    p, k = L.shape
    S = L @ L.T + np.diag(psi)
    F = np.log(np.linalg.det(S)) + np.trace(Rm @ np.linalg.inv(S)) - np.log(np.linalg.det(Rm)) - p
    df = ((p - k) ** 2 - (p + k)) / 2
    chi2 = (n - 1 - (2 * p + 5) / 6 - 2 * k / 3) * F
    chi0 = -(n - 1 - (2 * p + 5) / 6) * np.log(np.linalg.det(Rm))
    df0 = p * (p - 1) / 2
    rmsea = math.sqrt(max(chi2 - df, 0) / (df * (n - 1))) if df > 0 else float("nan")
    cfi = 1 - max(chi2 - df, 0) / max(chi0 - df0, chi2 - df, 1e-9)
    resid = Rm - S
    iu = np.triu_indices(p, 1)
    srmr = math.sqrt(np.mean(resid[iu] ** 2))
    pval = float(stats.chi2.sf(chi2, df)) if df > 0 else float("nan")
    bic = chi2 - df * math.log(n)
    return dict(chi2=float(chi2), df=float(df), p=pval, rmsea=float(rmsea), cfi=float(cfi), srmr=float(srmr), bic=float(bic))


def varimax(L, it=100):
    p, k = L.shape
    if k < 2:
        return L
    Rr = np.eye(k)
    d = 0
    for _ in range(it):
        Lr = L @ Rr
        u, s, vt = np.linalg.svd(L.T @ (Lr ** 3 - Lr @ np.diag((Lr ** 2).sum(0)) / p))
        Rr = u @ vt
        if s.sum() < d * (1 + 1e-6):
            break
        d = s.sum()
    return L @ Rr


def factor_scores(Z, Rm, L):
    return Z @ np.linalg.solve(Rm, L[:, 0])


def fscore(X, L=None):
    X = np.asarray(X, float)
    Rm = corr(X)
    if L is None:
        L, _ = ml_fa(Rm, 1)
    Z = (X - X.mean(0)) / X.std(0, ddof=1)
    w = np.linalg.solve(Rm, L[:, 0])
    return zstd(Z @ w), L[:, 0], w


def pc1(X):
    X = np.asarray(X, float)
    Rm = corr(X)
    _, V = np.linalg.eigh(Rm)
    v = V[:, -1] * np.sign(V[:, -1].sum())
    Z = (X - X.mean(0)) / X.std(0, ddof=1)
    return zstd(Z @ v)


def ew(X):
    X = np.asarray(X, float)
    Z = (X - X.mean(0)) / X.std(0, ddof=1)
    return zstd(Z.mean(1))


def kmo(Rm):
    iR = np.linalg.inv(Rm)
    d = np.sqrt(np.outer(np.diag(iR), np.diag(iR)))
    P = -iR / d
    iu = ~np.eye(len(Rm), dtype=bool)
    return float((Rm[iu] ** 2).sum() / ((Rm[iu] ** 2).sum() + (P[iu] ** 2).sum()))


def bartlett(Rm, n):
    p = len(Rm)
    chi = -(n - 1 - (2 * p + 5) / 6) * np.log(np.linalg.det(Rm))
    df = p * (p - 1) / 2
    return dict(chi2=float(chi), df=float(df), p=float(stats.chi2.sf(chi, df)))


def tucker(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return float(a @ b / math.sqrt((a @ a) * (b @ b)))


def parallel_analysis(X, nperm, rng):
    X = np.asarray(X, float)
    _, p = X.shape
    E = np.empty((nperm, p))
    for b in range(nperm):
        Y = np.column_stack([rng.permutation(X[:, j]) for j in range(p)])
        E[b] = eigs(Y)
    obs = eigs(X)
    thr = np.percentile(E, 95, axis=0)
    return dict(
        observed=obs.tolist(),
        threshold=thr.tolist(),
        n_retained=int(np.argmax(np.r_[obs <= thr, True])),
        p_first=float((E[:, 0] >= obs[0]).mean()),
        null_mean=E.mean(0).tolist(),
    )


def within_pa(resid, groups, nperm, rng):
    X = np.asarray(resid, float)
    obs = eigs(X)
    E = np.empty((nperm, X.shape[1]))
    gidx = [np.where(groups == g)[0] for g in np.unique(groups)]
    for b in range(nperm):
        Y = X.copy()
        for j in range(X.shape[1]):
            for ix in gidx:
                Y[ix, j] = X[rng.permutation(ix), j]
        E[b] = eigs(Y)
    thr = np.percentile(E, 95, axis=0)
    return dict(
        observed=obs.tolist(),
        threshold=thr.tolist(),
        p_first=float((E[:, 0] >= obs[0]).mean()),
        n_retained_sequential=int(np.argmax(np.r_[obs <= thr, True])),
    )


def rci(x, y):
    r = float(np.corrcoef(x, y)[0, 1])
    z = np.arctanh(r)
    se = 1 / np.sqrt(len(x) - 3)
    return r, np.tanh([z - 1.96 * se, z + 1.96 * se]).tolist()


def tci(d):
    d = np.asarray(d, float)
    se = d.std(ddof=1) / np.sqrt(len(d))
    q = stats.t.ppf(0.975, len(d) - 1)
    return [float(d.mean() - q * se), float(d.mean() + q * se)]


def rmsea_ci(chi2, df, n):
    def lam_for(q):
        if stats.chi2.cdf(chi2, df) < q:
            return 0.0
        return optimize.brentq(lambda lam: ncx2.cdf(chi2, df, lam) - q, 1e-9, 200)

    lo = lam_for(0.95)
    hi = lam_for(0.05)
    return [float(np.sqrt(lo / (df * (n - 1)))), float(np.sqrt(hi / (df * (n - 1))))]


def aggregate_nominal(inst, item, answers, rng):
    answers = [a for a in answers if isinstance(a, dict)]
    if not answers:
        return None
    if inst in ("MAT", "LOG"):
        out = {}
        for k in sorted({k for a in answers for k in a}):
            vals = [norm(a.get(k, "")) for a in answers if a.get(k) is not None]
            if vals:
                cnt = collections.Counter(vals)
                top = max(cnt.values())
                out[k] = rng.choice(sorted([v for v, c in cnt.items() if c == top]))
        if inst == "MAT":
            out = {k: v.upper() for k, v in out.items()}
        return out
    if inst == "EST":
        out = {}
        for k in sorted({k for a in answers for k in a}):
            vals = []
            for a in answers:
                try:
                    vals.append(float(str(a.get(k)).replace(",", "")))
                except Exception:
                    pass
            if vals:
                out[k] = float(np.median(vals))
        return out
    if inst == "GEN":
        cap = item["truth"]["cap"]
        out = {}
        for pk in ("p1", "p2"):
            lists = [a.get(pk, []) if isinstance(a.get(pk, []), list) else [] for a in answers]
            merged, seen = [], set()
            for i in range(max([len(lst) for lst in lists] + [0])):
                for lst in lists:
                    if i < len(lst):
                        try:
                            key = tuple(sorted(int(v) for v in lst[i]))
                        except Exception:
                            key = ("bad", i, id(lst))
                        if key not in seen:
                            seen.add(key)
                            merged.append(lst[i])
            out[pk] = merged[:cap]
        return out
    return None


def itemize_split_half(inst, item, ans):
    t = item["truth"]
    if not isinstance(ans, dict):
        ans = {}
    if inst == "MAT":
        return [float(re.sub(r"[^A-H]", "", str(ans.get(f"m{j + 1}", "")).upper())[:1] == k) for j, k in enumerate(t["keys"])]
    if inst == "LOG":
        return [float(norm(ans.get(f"q{j + 1}", "")) == norm(a)) for j, a in enumerate(t["answers"])]
    if inst == "EST":
        out = []
        for j, a in enumerate(t["answers"]):
            try:
                v = float(str(ans.get(f"c{j + 1}")).replace(",", ""))
                out.append(max(0.0, 1 - abs(v - a) / max(a, 1)))
            except Exception:
                out.append(0.0)
        return out
    if inst in ("GEN", "PLAN"):
        key = "p" if inst == "GEN" else "t"
        sub = []
        for j in range(2):
            a2 = {f"{key}1": ans.get(f"{key}{j + 1}", [])}
            it2 = json.loads(json.dumps(item))
            if inst == "GEN":
                it2["truth"]["puzzles"] = [item["truth"]["puzzles"][j]]
            else:
                it2["truth"]["problems"] = [item["truth"]["problems"][j]]
            sub.append(SCORE[inst](it2, a2))
        return sub
    return None


def json_default(obj):
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, tuple):
        return list(obj)
    return str(obj)


def clean_keys(x):
    if isinstance(x, dict):
        return {str(k): clean_keys(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean_keys(v) for v in x]
    return x


# ------------------------------------------------------------------ Stage 0: rescore raw episodes
def rescore_raw(items, raw_paths, out_csv):
    seen = {}
    for path in raw_paths:
        with path.open(encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                d = json.loads(line)
                if d.get("done"):
                    seen[d["spec"]["eid"]] = d
    rows = []
    for eid, d in seen.items():
        sp = d["spec"]
        it = items[d["item_id"]]
        sc_val, parsed = score_episode_text(it, d["final_text"] or "")
        toks = [tok_counts(c.get("usage")) for c in d["calls"]]
        n = 1 if sp["kind"] == "solo" else len(sp["models"])
        words = [0] * n
        turns = [0] * n
        for c in d["calls"]:
            if c["tag"] != "solo":
                words[c["member"]] += len((c.get("text") or "").split())
                turns[c["member"]] += 1
        nexts = [c.get("next_parsed") for c in d["calls"] if "next_parsed" in c]
        rows.append(
            dict(
                eid=eid,
                kind=sp["kind"],
                inst=it["inst"],
                level=it["level"],
                iid=it["iid"],
                model=sp.get("model", ""),
                models="|".join(sp.get("models", [])),
                persona=sp.get("persona", ""),
                personas="|".join(sp.get("personas", [])),
                protocol=sp.get("protocol", ""),
                size=n,
                team_id=sp.get("team_id", ""),
                arm=sp.get("arm", ""),
                rep=sp.get("rep", ""),
                score=sc_val,
                parsed=int(parsed),
                n_calls=len(d["calls"]),
                n_err=sum(1 for c in d["calls"] if c.get("err")),
                n_trunc=sum(1 for c in d["calls"] if c.get("stop") == "max_tokens"),
                final_trunc=int(bool(d["calls"]) and d["calls"][-1].get("stop") == "max_tokens"),
                tokens=sum(t[0] for t in toks),
                out_tokens=sum(t[1] for t in toks),
                words_total=sum(words),
                word_gini=gini(words) if n > 1 else 0.0,
                turn_gini=gini(turns) if n > 1 else 0.0,
                silent=sum(1 for w in words if w == 0) if n > 1 else 0,
                next_ok=(sum(x is not None for x in nexts) / len(nexts)) if nexts else "",
                final_member=d["calls"][-1]["member"] if d["calls"] else "",
            )
        )
    with out_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return pd.read_csv(out_csv), seen


# ------------------------------------------------------------------ main pipeline
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parent.parent
    parser.add_argument("--data", type=Path, default=root / "data")
    parser.add_argument("--out", type=Path, default=root / "outputs" / "study1")
    args = parser.parse_args()

    data_dir = args.data
    out_dir = args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    items = {it["iid"]: it for it in json.loads((data_dir / "design" / "items_prod.json").read_text(encoding="utf-8"))}
    tdefs = {t["team_id"]: t for t in json.loads((data_dir / "design" / "team_definitions.json").read_text(encoding="utf-8"))}
    raw_paths = sorted((data_dir / "raw").glob("raw_shard*.jsonl"))

    S, raw = rescore_raw(items, raw_paths, out_dir / "scores.csv")
    print(f"[Stage 0] Rescored {len(S)} episodes ({len(raw)} raw JSON records).")

    # ------------------------------------------------------------------ Stage 1: core structure & scores
    RNG_CORE = np.random.default_rng(20261018)
    NB_CORE = 2000
    NPA_CORE = 1000
    R = {}

    def full_structure(X, label):
        X = np.asarray(X, float)
        n, p = X.shape
        Z = (X - X.mean(0)) / X.std(0, ddof=1)
        Rm = corr(X)
        e, share = eig_share(X)
        pa = parallel_analysis(X, NPA_CORE, RNG_CORE)
        L1, psi1 = ml_fa(Rm, 1)
        f1 = fa_fit(Rm, L1, psi1, n)
        L2, psi2 = ml_fa(Rm, 2)
        f2 = fa_fit(Rm, L2, psi2, n)
        iu = np.triu_indices(p, 1)
        boot = []
        for _ in range(NB_CORE):
            idx = RNG_CORE.integers(0, n, n)
            try:
                boot.append(eig_share(X[idx])[1])
            except Exception:
                pass
        out = dict(
            n=n,
            p=p,
            mean_r=float(Rm[iu].mean()),
            min_r=float(Rm[iu].min()),
            max_r=float(Rm[iu].max()),
            n_negative_r=int((Rm[iu] < 0).sum()),
            eigen=e.tolist(),
            first_share=float(share),
            second_share=float(e[1] / p),
            first_share_ci=np.percentile(boot, [2.5, 97.5]).tolist(),
            parallel=pa,
            kmo=kmo(Rm),
            bartlett=bartlett(Rm, n),
            ml1_loadings=L1[:, 0].tolist(),
            ml1_ave=float(np.mean(L1[:, 0] ** 2)),
            ml1_fit=f1,
            ml2_loadings_varimax=varimax(L2).tolist(),
            ml2_fit=f2,
            lr_1v2=dict(
                chi2=f1["chi2"] - f2["chi2"],
                df=f1["df"] - f2["df"],
                p=float(stats.chi2.sf(f1["chi2"] - f2["chi2"], f1["df"] - f2["df"])),
            ),
            corr=Rm.tolist(),
        )
        R[f"structure_{label}"] = out
        _, V = np.linalg.eigh(Rm)
        pc_vec = V[:, -1] * np.sign(V[:, -1].sum())
        return out, factor_scores(Z, Rm, L1), Z @ pc_vec

    R["n_episodes"] = dict(scored=int(len(S)), solo=int((S.kind == "solo").sum()), team=int((S.kind == "team").sum()))
    R["parse"] = dict(
        solo=float(S[S.kind == "solo"].parsed.mean()),
        team=float(S[S.kind == "team"].parsed.mean()),
        finalize_calls=int(sum(1 for d in raw.values() for c in d["calls"] if c["tag"] == "finalize")),
        api_errors=int(S.n_err.sum()),
    )
    R["tokens"] = dict(
        total=int(S.tokens.sum()),
        solo_mean=float(S[S.kind == "solo"].tokens.mean()),
        team_mean=float(S[S.kind == "team"].tokens.mean()),
        calls=int(S.n_calls.sum()),
    )

    ind = S[S.kind == "solo"].copy()
    ind["agent"] = ind.eid.str.rsplit("-", n=1).str[0]
    IW = ind.pivot_table(index="agent", columns="inst", values="score")
    meta = ind.groupby("agent").agg(model=("model", "first"), persona=("persona", "first"))
    IW = IW.join(meta).dropna(subset=TASKS)

    s_ind, gML, gPC = full_structure(IW[TASKS].values, "individuals")
    IW["g"] = zstd(gML)
    IW["g_pc"] = zstd(gPC)
    IW["battery_mean"] = IW[TASKS].mean(1)
    R["individual_model_means"] = IW.groupby("model")[TASKS + ["CRIT", "TOM", "g", "battery_mean"]].mean().round(4).to_dict("index")
    a_ind = smf.ols("g ~ C(model)", data=IW).fit()
    R["individual_g_model_eta2"] = float(a_ind.ess / (a_ind.ess + a_ind.ssr))
    R["individual_g_model_F_p"] = float(a_ind.f_pvalue)
    R["individual_g_vs_CRIT_r"] = float(stats.pearsonr(IW.g, IW.CRIT)[0])
    R["individual_g_vs_TOM_r"] = float(stats.pearsonr(IW.g, IW.TOM)[0])
    a_pers = smf.ols("g ~ C(model) + C(persona)", data=IW).fit()
    R["individual_persona_p"] = float(
        a_pers.f_test(" , ".join([f"C(persona)[T.{p}] = 0" for p in sorted(IW.persona.unique())[1:]])).pvalue
    )
    X7 = IW[TASKS + ["TOM"]].values
    R7 = corr(X7)
    e7, V7 = np.linalg.eigh(R7)
    v7 = V7[:, -1] * np.sign(V7[:, -1].sum())
    R["tom_loading_on_individual_pc1"] = float((v7 * np.sqrt(e7[-1]))[-1])
    IW.to_csv(out_dir / "individuals_wide.csv")

    def member_stats(models, personas):
        gs, toms, bms, crits = [], [], [], []
        for m, p in zip(models, personas):
            sub = IW[(IW.model == m) & (IW.persona == p)]
            gs.append(sub.g.mean())
            toms.append(sub.TOM.mean())
            bms.append(sub.battery_mean.mean())
            crits.append(sub.CRIT.mean())
        return np.array(gs), np.array(toms), np.array(bms), np.array(crits)

    tm = S[S.kind == "team"].copy()
    TW = tm.pivot_table(index="team_id", columns="inst", values="score")
    PW = tm.pivot_table(index="team_id", columns="inst", values="parsed")
    proc = (
        tm[tm.inst.isin(TASKS)]
        .groupby("team_id")
        .agg(
            word_gini=("word_gini", "mean"),
            turn_gini=("turn_gini", "mean"),
            silent=("silent", "mean"),
            tokens=("tokens", "sum"),
            words=("words_total", "mean"),
            parsed=("parsed", "mean"),
        )
    )
    rows = []
    for tid in TW.index:
        t = tdefs[tid]
        g_m, tom_m, bm_m, _ = member_stats(t["models"], t["personas"])
        rows.append(
            dict(
                team_id=tid,
                arm=t["arm"],
                size=t["size"],
                protocol=t["protocol"],
                persona_on=int(t["persona_on"]),
                n_models=len(set(t["models"])),
                model=t["models"][0] if len(set(t["models"])) == 1 else "mixed",
                mean_g=g_m.mean(),
                max_g=g_m.max(),
                min_g=g_m.min(),
                sd_g=g_m.std(ddof=0),
                mean_tom=tom_m.mean(),
                max_tom=tom_m.max(),
                mean_bm=bm_m.mean(),
                max_bm=bm_m.max(),
                retest_of=t.get("retest_of", ""),
            )
        )
    TD = pd.DataFrame(rows).set_index("team_id").join(TW).join(proc)
    TD["equality"] = 1 - TD.word_gini
    R["team_missing_cells"] = int(TD[TASKS + ["CRIT"]].isna().sum().sum())
    for c_ in TASKS + ["CRIT"]:
        TD[c_] = TD[c_].fillna(TD[c_].mean())
    T = TD[TD.arm.isin(["homogeneous", "heterogeneous"])].copy()
    RET = TD[TD.arm.str.endswith("retest")].copy()
    R["n_teams"] = dict(
        main=int(len(T)),
        homogeneous=int((T.arm == "homogeneous").sum()),
        heterogeneous=int((T.arm == "heterogeneous").sum()),
        retest=int(len(RET)),
    )
    R["team_task_means"] = T[TASKS + ["CRIT"]].agg(["mean", "std"]).round(4).to_dict()

    s_team, cML, cPC = full_structure(T[TASKS].values, "teams")
    T["c"] = zstd(cML)
    T["c_pc"] = zstd(cPC)
    R["c_ml_vs_pc_r"] = float(stats.pearsonr(T.c, T.c_pc)[0])
    R["tucker_team_vs_individual"] = tucker(s_team["ml1_loadings"], s_ind["ml1_loadings"])
    for arm in ("homogeneous", "heterogeneous"):
        full_structure(T[T.arm == arm][TASKS].values, f"teams_{arm}")
    Lm = np.array(s_team["ml1_loadings"])

    # Baseline H3 (pre-specified standardized HC3 OLS) & H4 (pre-specified incremental R2)
    Zv = T.copy()
    for v in ("c", "mean_tom", "equality", "mean_g"):
        Zv[v] = zstd(Zv[v])
    m3z = smf.ols("c ~ mean_tom + equality + mean_g + C(size) + C(protocol) + persona_on + C(arm)", data=Zv).fit(cov_type="HC3")
    wt_chi2 = m3z.wald_test("mean_tom = 0, equality = 0", scalar=True, use_f=False)
    wt_f = m3z.wald_test("mean_tom = 0, equality = 0", scalar=True, use_f=True)
    R["H3_core"] = dict(
        params=m3z.params.round(4).to_dict(),
        se=m3z.bse.round(4).to_dict(),
        p=m3z.pvalues.round(6).to_dict(),
        R2=float(m3z.rsquared),
        wald_chi2=float(wt_chi2.statistic),
        wald_chi2_p=float(wt_chi2.pvalue),
        wald_F=float(wt_f.statistic),
        wald_F_p=float(wt_f.pvalue),
        r_c_tom=float(stats.pearsonr(T.c, T.mean_tom)[0]),
        r_c_equality=float(stats.pearsonr(T.c, T.equality)[0]),
        r_c_mean_g=float(stats.pearsonr(T.c, T.mean_g)[0]),
        equality_by_protocol=T.groupby("protocol").equality.mean().round(4).to_dict(),
        silent_by_protocol=T.groupby("protocol").silent.mean().round(4).to_dict(),
    )

    m_g = smf.ols("CRIT ~ mean_g + max_g", data=T).fit()
    m_cg = smf.ols("CRIT ~ c + mean_g + max_g", data=T).fit()
    an_h4 = m_cg.compare_f_test(m_g)
    bR = []
    for _ in range(NB_CORE):
        idx = RNG_CORE.integers(0, len(T), len(T))
        Sub = T.iloc[idx]
        try:
            bR.append(smf.ols("CRIT ~ c + mean_g + max_g", Sub).fit().rsquared - smf.ols("CRIT ~ mean_g + max_g", Sub).fit().rsquared)
        except Exception:
            pass
    rc = stats.pearsonr(T.c, T.CRIT)
    R["H4_core"] = dict(
        r_c_crit=float(rc[0]),
        p_r=float(rc[1]),
        R2_g=float(m_g.rsquared),
        R2_c_only=float(smf.ols("CRIT ~ c", data=T).fit().rsquared),
        R2_cg=float(m_cg.rsquared),
        dR2=float(m_cg.rsquared - m_g.rsquared),
        dR2_ci=np.percentile(bR, [2.5, 97.5]).tolist(),
        F=float(an_h4[0]),
        p=float(an_h4[1]),
    )

    # Retest & split-half & baseline robustness
    rt_pairs = [(row["retest_of"], tid) for tid, row in RET.iterrows() if row["retest_of"] in TD.index]
    RT_dict = dict(n=len(rt_pairs))
    for t_ in TASKS + ["CRIT"]:
        a_ = np.array([TD.loc[o, t_] for o, _ in rt_pairs])
        b_ = np.array([TD.loc[r_, t_] for _, r_ in rt_pairs])
        RT_dict[t_] = float(stats.pearsonr(a_, b_)[0]) if a_.std() > 0 and b_.std() > 0 else float("nan")
    mu_t, sd_t = T[TASKS].mean(), T[TASKS].std()
    Rm_main = corr(T[TASKS].values)

    def cscore_apply(df):
        Zx = ((df[TASKS] - mu_t) / sd_t).values
        return Zx @ np.linalg.solve(Rm_main, Lm)

    ca = cscore_apply(TD.loc[[o for o, _ in rt_pairs]])
    cb = cscore_apply(TD.loc[[r_ for _, r_ in rt_pairs]])
    RT_dict["c"] = float(stats.pearsonr(ca, cb)[0])
    RT_dict["task_mean"] = float(np.nanmean([RT_dict[t_] for t_ in TASKS]))
    R["retest"] = RT_dict
    RT_df = pd.DataFrame(dict(original=[o for o, _ in rt_pairs], retest=[r_ for _, r_ in rt_pairs], c_original=ca, c_retest=cb))
    RT_df.to_csv(out_dir / "retest.csv", index=False)

    sh = {}
    for inst in ("GEN", "MAT", "LOG", "EST", "PLAN"):
        iid = [k for k in items if items[k]["inst"] == inst][0]
        halves = []
        for tid in T.index:
            d = raw.get(f"{tid}-{inst}")
            if d is None:
                continue
            v = itemize_split_half(inst, items[iid], extract_json(d["final_text"] or ""))
            halves.append((np.mean(v[0::2]), np.mean(v[1::2])))
        h = np.array(halves)
        r_ = float(stats.pearsonr(h[:, 0], h[:, 1])[0]) if h[:, 0].std() > 0 and h[:, 1].std() > 0 else float("nan")
        sh[inst] = dict(r_half=r_, spearman_brown=float(2 * r_ / (1 + r_)) if r_ == r_ else float("nan"))
    R["split_half"] = sh

    rob = {}
    for t_ in TASKS:
        keep = [x for x in TASKS if x != t_]
        X = T[keep].values
        _, s_ = eig_share(X)
        Rk = corr(X)
        Lk, _ = ml_fa(Rk, 1)
        ck = factor_scores((X - X.mean(0)) / X.std(0, ddof=1), Rk, Lk)
        rob[f"drop_{t_}"] = dict(first_share=float(s_), r_c_crit=float(stats.pearsonr(ck, T.CRIT)[0]))
    sub_idx = 0
    for grp, col in (("protocol", "protocol"), ("size", "size")):
        for v, Sub in T.groupby(col):
            _, s_ = eig_share(Sub[TASKS].values)
            pa_ = parallel_analysis(Sub[TASKS].values, 10000, np.random.default_rng(20261226 + sub_idx))
            sub_idx += 1
            rob[f"{grp}_{v}"] = dict(
                n=int(len(Sub)),
                first_share=float(s_),
                pa_threshold=float(pa_["threshold"][0]),
                p_first=float(pa_["p_first"]),
                n_perm=10000,
            )
    B_bin = (T[TASKS] >= 0.999).astype(float)
    B_bin = B_bin.loc[:, B_bin.std() > 0]
    if B_bin.shape[1] >= 3:
        _, s_ = eig_share(B_bin.values)
        rob["binary_scoring"] = dict(
            first_share=float(s_),
            tasks=list(B_bin.columns),
            pa_threshold=float(parallel_analysis(B_bin.values, 500, RNG_CORE)["threshold"][0] / B_bin.shape[1]),
        )
    PX = T[TASKS].copy()
    for t_ in TASKS:
        PX.loc[PW.loc[T.index, t_] == 0, t_] = np.nan
    PX = PX.fillna(PX.mean())
    _, s_ = eig_share(PX.values)
    rob["parse_failures_mean_imputed"] = dict(
        first_share=float(s_), n_failures=int((PW.loc[T.index, TASKS] == 0).sum().sum())
    )
    rob["pc1_r_c_crit"] = float(stats.pearsonr(T.c_pc, T.CRIT)[0])
    rob["spearman_c_crit"] = float(stats.spearmanr(T.c, T.CRIT)[0])
    R["robustness"] = rob

    print("[Stage 1] Core psychometric structure and baseline models complete.")

    # ------------------------------------------------------------------ Stage 2: comprehensive analysis suite
    RNG = np.random.default_rng(20261214)
    OUT = {}
    HOMm = T.arm == "homogeneous"

    def member_vals(series_by_agent):
        s = pd.Series(series_by_agent, index=IW.index)
        look = {k: s[grp.index].mean() for k, grp in IW.groupby(["model", "persona"])}
        mean_v, max_v = [], []
        for tid in T.index:
            v = [look[(m, p)] for m, p in zip(tdefs[tid]["models"], tdefs[tid]["personas"])]
            mean_v.append(np.mean(v))
            max_v.append(np.max(v))
        return np.array(mean_v), np.array(max_v)

    def suite(c_vec, g_vec, label, tasks_used):
        d = T.copy()
        d["cx"] = c_vec
        mg, xg = member_vals(g_vec)
        d["mgx"] = mg
        d["xgx"] = xg
        H_ = d[HOMm]
        M_ = d[~HOMm]
        a = smf.ols("cx ~ C(model)", H_).fit()
        eta = a.ess / (a.ess + a.ssr)
        b = smf.ols("cx ~ mgx", H_).fit()
        res = H_[tasks_used] - H_.groupby("model")[tasks_used].transform("mean")
        pa = within_pa(res.values, H_.model.values, 1000, RNG)
        div = M_.cx - b.predict(M_)
        tt = stats.ttest_1samp(div, 0)
        m0 = smf.ols("CRIT ~ mgx + xgx", d).fit()
        m1 = smf.ols("CRIT ~ cx + mgx + xgx", d).fit()
        modelmeans = H_.groupby("model").agg(c=("cx", "mean"))
        gm = pd.Series(g_vec, index=IW.index).groupby(IW.model).mean()
        rmod = np.corrcoef(modelmeans.c.values, gm[modelmeans.index].values)[0, 1]
        return dict(
            label=label,
            r_c_GEN=float(np.corrcoef(c_vec, d.GEN)[0, 1]),
            r_g_GEN=float(np.corrcoef(g_vec, IW.GEN)[0, 1]),
            eta2_model=float(eta),
            R2_c_on_member_g=float(b.rsquared),
            r_model_level_10solo=float(rmod),
            within_resid_first=float(pa["observed"][0]),
            within_thr=float(pa["threshold"][0]),
            within_p=pa["p_first"],
            dividend=float(div.mean()),
            dividend_p2=float(tt.pvalue),
            r_c_crit=float(np.corrcoef(d.cx, d.CRIT)[0, 1]),
            dR2=float(m1.rsquared - m0.rsquared),
            dR2_p=float(m1.compare_f_test(m0)[1]),
        )

    T5 = [t for t in TASKS if t != "GEN"]
    c5, _, _ = fscore(T[T5].values)
    g5, _, _ = fscore(IW[T5].values)
    T4 = [t for t in TASKS if t not in ("MAT", "PLAN")]
    c4, _, _ = fscore(T[T4].values)
    g4, _, _ = fscore(IW[T4].values)
    sens_rows = [
        suite(T.c.values, IW.g.values, "ML regression scores (original)", TASKS),
        suite(c5, g5, "ML scores without brainstorming (both)", T5),
        suite(ew(T[TASKS].values), ew(IW[TASKS].values), "Equal-weight z composite", TASKS),
        suite(pc1(T[TASKS].values), pc1(IW[TASKS].values), "First principal component", TASKS),
        suite(ew(T[T5].values), ew(IW[T5].values), "Equal-weight composite without brainstorming", T5),
        suite(c4, g4, "ML scores without matrix reasoning and planning", T4),
    ]
    OUT["score_sensitivity"] = pd.DataFrame(sens_rows).set_index("label").round(4).to_dict("index")

    # H1 decomposition, variance components, LOMO, design effects
    H = T[HOMm].copy()
    M = T[~HOMm].copy()
    gm10 = IW.groupby("model").g.mean()
    H["g_model"] = H.model.map(gm10)
    H["g_dev"] = H.mean_g - H.g_model
    h1 = {}
    a1 = smf.ols("c ~ C(model)", H).fit()
    K, N_hom = 6, len(H)
    ssb, ssw = a1.ess, a1.ssr
    msb, msw = ssb / (K - 1), ssw / (N_hom - K)
    n0 = N_hom / K
    h1["eta2"] = float(ssb / (ssb + ssw))
    h1["omega2"] = float((ssb - (K - 1) * msw) / (ssb + ssw + msw))
    h1["ICC1"] = float((msb - msw) / (msb + (n0 - 1) * msw))
    h1["F"] = float(a1.fvalue)
    h1["p"] = float(a1.f_pvalue)
    h1["eta2_by_task"] = {
        t_: float(smf.ols(f"{t_} ~ C(model)", H).fit().rsquared) for t_ in TASKS + ["CRIT"]
    }
    for formula in ("c ~ mean_g", "c ~ g_model", "c ~ g_model + g_dev", "c ~ C(model) + g_dev"):
        mod = smf.ols(formula, H).fit()
        h1["R2: " + formula] = float(mod.rsquared)
        if "g_dev" in formula:
            h1["g_dev b/p: " + formula] = [float(mod.params["g_dev"]), float(mod.pvalues["g_dev"])]
    mm = H.groupby("model").agg(c=("c", "mean"), g_team=("mean_g", "mean"))
    mm["g10"] = gm10
    b_fit = np.polyfit(mm.g10, mm.c, 1)
    pred = np.polyval(b_fit, mm.g10)
    mm["dev_from_g10_line"] = mm.c - pred
    h1["between_model_R2_g10"] = float(1 - ((mm.c - pred) ** 2).sum() / ((mm.c - mm.c.mean()) ** 2).sum())
    b2_fit = np.polyfit(mm.g_team, mm.c, 1)
    pred2 = np.polyval(b2_fit, mm.g_team)
    h1["between_model_R2_gteam"] = float(1 - ((mm.c - pred2) ** 2).sum() / ((mm.c - mm.c.mean()) ** 2).sum())
    h1["r_model_g10"] = float(np.corrcoef(mm.c, mm.g10)[0, 1])
    h1["rho_model_g10"] = float(stats.spearmanr(mm.c, mm.g10)[0])
    h1["r_model_gteam"] = float(np.corrcoef(mm.c, mm.g_team)[0, 1])
    h1["rho_model_gteam"] = float(stats.spearmanr(mm.c, mm.g_team)[0])
    mm_lab = mm.copy()
    mm_lab.index = [MLAB[i] for i in mm_lab.index]
    h1["model_table"] = mm_lab.round(4).to_dict("index")

    lomo = {}
    for m in MODELS:
        Hs = H[H.model != m]
        a_ = smf.ols("c ~ C(model)", Hs).fit()
        mm_ = mm_lab.drop(MLAB[m])
        lomo[MLAB[m]] = dict(
            eta2=float(a_.ess / (a_.ess + a_.ssr)),
            R2_mean_g=float(smf.ols("c ~ mean_g", Hs).fit().rsquared),
            r_model=float(np.corrcoef(mm_.c, mm_.g10)[0, 1]),
        )
    h1["lomo"] = lomo

    fd = smf.ols("c ~ C(model) + C(size) + C(protocol) + persona_on", H).fit()
    h1["design"] = {
        k: [float(fd.params[k]), float(fd.conf_int().loc[k, 0]), float(fd.conf_int().loc[k, 1]), float(fd.pvalues[k])]
        for k in fd.params.index
        if not k.startswith("C(model)") and k != "Intercept"
    }
    an_fd = sm.stats.anova_lm(fd, typ=2)
    tot_ss = ((H.c - H.c.mean()) ** 2).sum()
    h1["partial_eta2"] = {
        i: float(an_fd.loc[i, "sum_sq"] / (an_fd.loc[i, "sum_sq"] + an_fd.loc["Residual", "sum_sq"]))
        for i in an_fd.index
        if i != "Residual"
    }
    h1["share_total"] = {i: float(an_fd.loc[i, "sum_sq"] / tot_ss) for i in an_fd.index if i != "Residual"}
    h1["p_size"] = float(an_fd.loc["C(size)", "PR(>F)"])
    h1["p_protocol"] = float(an_fd.loc["C(protocol)", "PR(>F)"])
    prof = {}
    for t_ in TASKS:
        f_ = smf.ols(f"{t_} ~ C(model) + C(size) + C(protocol) + persona_on", H).fit()
        prof[t_] = dict(
            MGR=float(f_.params["C(protocol)[T.MGR]"]),
            RR=float(f_.params["C(protocol)[T.RR]"]),
            size3=float(f_.params["C(size)[T.3]"]),
            size4=float(f_.params["C(size)[T.4]"]),
            p_proto=float(f_.f_test("C(protocol)[T.MGR] = 0, C(protocol)[T.RR] = 0").pvalue),
            p_size=float(f_.f_test("C(size)[T.3] = 0, C(size)[T.4] = 0").pvalue),
        )
    h1["task_profile_design"] = prof
    OUT["H1"] = h1

    # Within-model residual structure & power simulation
    res = H[TASKS] - H.groupby("model")[TASKS].transform("mean")
    Rres = corr(res.values)
    iu = np.triu_indices(6, 1)
    r_out = dict(
        resid_corr=pd.DataFrame(Rres, index=TASKS, columns=TASKS).round(4).to_dict(),
        mean_r=float(Rres[iu].mean()),
    )
    grp_h = [np.where(H.model.values == m)[0] for m in MODELS]
    X_h = H[TASKS].values
    bs_r = []
    for _ in range(5000):
        idx = np.concatenate([RNG.choice(g, len(g)) for g in grp_h])
        Xb = X_h[idx].reshape(6, 9, 6)
        Rr = (Xb - Xb.mean(axis=1, keepdims=True)).reshape(54, 6)
        if (Rr.std(0) > 0).all():
            bs_r.append(corr(Rr)[iu].mean())
    r_out["mean_r_ci"] = np.percentile(bs_r, [2.5, 97.5]).tolist()
    pa_w = within_pa(res.values, H.model.values, 5000, RNG)
    r_out["pa_within_perm"] = pa_w
    resd = np.column_stack([smf.ols(f"{t_} ~ C(model)+C(size)+C(protocol)+persona_on", H).fit().resid for t_ in TASKS])
    r_out["pa_design_adjusted"] = within_pa(resd, H.model.values, 5000, RNG)
    r_out["mean_r_design_adjusted"] = float(corr(resd)[iu].mean())

    def sim_power(rho, nsim=2000, marg=None):
        lam = np.sqrt(rho)
        hits = 0
        marg_sorted = np.sort(marg, axis=0) if marg is not None else None
        for _ in range(nsim):
            Y = lam * RNG.standard_normal((54, 1)) + np.sqrt(1 - rho) * RNG.standard_normal((54, 6))
            if marg_sorted is not None:
                order_y = np.argsort(Y, axis=0)
                Yr = np.empty_like(Y)
                for j in range(6):
                    Yr[order_y[:, j], j] = marg_sorted[:, j]
                Y = Yr
            Y3 = Y.reshape(6, 9, 6)
            Yc = (Y3 - Y3.mean(axis=1, keepdims=True)).reshape(54, 6)
            hits += eigs(Yc)[0] > pa_w["threshold"][0]
        return float(hits / nsim)

    r_out["sensitivity_power"] = {
        str(rho): dict(gauss=sim_power(rho, 2000), empirical_margins=sim_power(rho, 2000, marg=res.values))
        for rho in (0.05, 0.10, 0.15, 0.20, 0.30)
    }
    OUT["residual"] = r_out

    # H2: inference schemes, joint composition, selection rules, submitter role
    h2 = {}
    Xt = T[TASKS].values
    Xi = IW[TASKS].values
    hom_idx = np.where(HOMm)[0]
    het_idx = np.where(~HOMm)[0]
    hom_groups = [hom_idx[T.model.values[hom_idx] == m] for m in MODELS]
    cellkey = (T["size"].astype(str) + T.protocol + T.persona_on.astype(str)).values
    het_groups = [het_idx[cellkey[het_idx] == k] for k in np.unique(cellkey[het_idx])]
    ind_groups = [np.where(IW.model.values == m)[0] for m in MODELS]
    lookkeys = [[(m, p) for m, p in zip(tdefs[t]["models"], tdefs[t]["personas"])] for t in T.index]
    grpIW = {k: v.index for k, v in IW.groupby(["model", "persona"])}
    pos = {a: i for i, a in enumerate(IW.index)}
    memb_idx = [[[pos[a] for a in grpIW[k]] for k in lk] for lk in lookkeys]

    def member_mean_fast(gv):
        return np.array([np.mean([gv[ix].mean() for ix in mi]) for mi in memb_idx])

    def dividend_fn(c_v, mg_v, hsel, msel):
        A = np.column_stack([np.ones(len(hsel)), mg_v[hsel]])
        beta = np.linalg.lstsq(A, c_v[hsel], rcond=None)[0]
        return float((c_v[msel] - (beta[0] + beta[1] * mg_v[msel])).mean())

    c0, mg0 = T.c.values, T.mean_g.values
    base_div = dividend_fn(c0, mg0, hom_idx, het_idx)
    A0 = np.column_stack([np.ones(len(hom_idx)), mg0[hom_idx]])
    beta0 = np.linalg.lstsq(A0, c0[hom_idx], rcond=None)[0]
    d0 = c0[het_idx] - (beta0[0] + beta0[1] * mg0[het_idx])

    res_boot = {k: [] for k in ("A_fixed_line", "B_both_arms", "C_stratified", "D_full_pipeline")}
    for b in range(10000):
        res_boot["A_fixed_line"].append(float(RNG.choice(d0, len(d0)).mean()))
        hb = RNG.choice(hom_idx, 54)
        mb = RNG.choice(het_idx, 54)
        res_boot["B_both_arms"].append(dividend_fn(c0, mg0, hb, mb))
        hs = np.concatenate([RNG.choice(g, len(g)) for g in hom_groups])
        ms = np.concatenate([RNG.choice(g, len(g)) for g in het_groups])
        res_boot["C_stratified"].append(dividend_fn(c0, mg0, hs, ms))
        if b < 3000:
            ib = np.concatenate([RNG.choice(g, len(g)) for g in ind_groups])
            Lgb, _ = ml_fa(corr(Xi[ib]), 1)
            Zi = (Xi - Xi[ib].mean(0)) / Xi[ib].std(0, ddof=1)
            gb = Zi @ np.linalg.solve(corr(Xi[ib]), Lgb[:, 0])
            gb = (gb - gb.mean()) / gb.std(ddof=1)
            tb = np.concatenate([hs, ms])
            Lcb, _ = ml_fa(corr(Xt[tb]), 1)
            Zt = (Xt - Xt[tb].mean(0)) / Xt[tb].std(0, ddof=1)
            cb = Zt @ np.linalg.solve(corr(Xt[tb]), Lcb[:, 0])
            cb = (cb - cb[tb].mean()) / cb[tb].std(ddof=1)
            res_boot["D_full_pipeline"].append(dividend_fn(cb, member_mean_fast(gb), hs, ms))
    boot_h2 = {
        k: dict(
            ci=np.percentile(v, [2.5, 97.5]).tolist(),
            p_two=float(2 * min((np.array(v) <= 0).mean(), (np.array(v) >= 0).mean())),
            n=len(v),
        )
        for k, v in res_boot.items()
    }
    tt_h2 = stats.ttest_1samp(d0, 0)
    h2["point"] = base_div
    h2["t_test"] = dict(t=float(tt_h2.statistic), p_two=float(tt_h2.pvalue))
    h2["boot"] = boot_h2

    fit_hc3 = smf.ols("c ~ mean_g", H).fit(cov_type="HC3")
    xbar = M.mean_g.mean()
    V_mat = fit_hc3.cov_params().values
    gvec = np.array([1.0, xbar])
    se_line = float(np.sqrt(gvec @ V_mat @ gvec))
    se_res = float(d0.std(ddof=1) / np.sqrt(54))
    se_tot = float(np.hypot(se_line, se_res))
    h2["analytic"] = dict(
        se_line=se_line, se_resid=se_res, se_total=se_tot, z=float(base_div / se_tot), p=float(2 * stats.norm.sf(abs(base_div / se_tot)))
    )

    for m in MODELS:
        T["w_" + MLAB[m].replace(" ", "").replace(".", "")] = [tdefs[t]["models"].count(m) / len(tdefs[t]["models"]) for t in T.index]
    wcols = [c for c in T.columns if c.startswith("w_")]
    T["het"] = (~HOMm).astype(int)
    jm = smf.ols("c ~ het + " + " + ".join(wcols[1:]) + " + C(size)+C(protocol)+persona_on", T).fit(cov_type="HC3")
    jm2 = smf.ols("c ~ het + mean_g + C(size)+C(protocol)+persona_on", T).fit(cov_type="HC3")
    h2["joint_composition"] = dict(b=float(jm.params["het"]), ci=jm.conf_int().loc["het"].tolist(), p=float(jm.pvalues["het"]))
    h2["joint_mean_g"] = dict(b=float(jm2.params["het"]), ci=jm2.conf_int().loc["het"].tolist(), p=float(jm2.pvalues["het"]))

    homc = H.groupby("model").c.mean()
    M = T[~HOMm].copy()
    best_oracle = [max(tdefs[t]["models"], key=lambda m: homc[m]) for t in M.index]
    best_prosp = [max(tdefs[t]["models"], key=lambda m: gm10[m]) for t in M.index]
    d_or = M.c.values - np.array([homc[m] for m in best_oracle])
    d_pr = M.c.values - np.array([homc[m] for m in best_prosp])
    add_mean = np.array([np.mean([homc[m] for m in tdefs[t]["models"]]) for t in M.index])
    h2["vs_best_oracle"] = dict(mean=float(d_or.mean()), ci=tci(d_or), p=float(stats.ttest_1samp(d_or, 0).pvalue))
    h2["vs_best_by_solo_g"] = dict(
        mean=float(d_pr.mean()),
        ci=tci(d_pr),
        p=float(stats.ttest_1samp(d_pr, 0).pvalue),
        frac_same_choice=float(np.mean(np.array(best_oracle) == np.array(best_prosp))),
    )
    h2["vs_add_mean"] = dict(
        mean=float((M.c.values - add_mean).mean()),
        ci=tci(M.c.values - add_mean),
        p=float(stats.ttest_1samp(M.c.values - add_mean, 0).pvalue),
    )
    q_hom = smf.ols("c ~ mean_g + I(mean_g**2)", data=H).fit()
    d_q = M.c.values - q_hom.predict(M).values
    h2["quadratic_g"] = dict(mean=float(d_q.mean()), ci=tci(d_q), p=float(stats.ttest_1samp(d_q, 0).pvalue))

    M["add_mean"] = add_mean
    M["add_max"] = [homc[m] for m in best_oracle]
    M["add_min"] = [min(homc[m] for m in tdefs[t]["models"]) for t in M.index]
    dm = smf.ols("c ~ add_mean + add_max + C(size)+C(protocol)", M).fit(cov_type="HC3")
    dm2 = smf.ols("c ~ add_min + add_max + C(size)+C(protocol)", M).fit(cov_type="HC3")
    h2["dominance"] = dict(
        b_mean=float(dm.params["add_mean"]),
        p_mean=float(dm.pvalues["add_mean"]),
        b_max=float(dm.params["add_max"]),
        p_max=float(dm.pvalues["add_max"]),
        b_min2=float(dm2.params["add_min"]),
        b_max2=float(dm2.params["add_max"]),
        p_min2=float(dm2.pvalues["add_min"]),
        p_max2=float(dm2.pvalues["add_max"]),
    )

    fm = S[(S.kind == "team") & (S.inst.isin(TASKS))].groupby("team_id").final_member.agg(lambda x: x.mode().iloc[0])
    M["sub_idx"] = fm.reindex(M.index).values
    M["sub_model"] = [tdefs[t]["models"][int(i)] for t, i in zip(M.index, M.sub_idx)]
    M["sub_g"] = M.sub_model.map(gm10)
    M["g_model_mean"] = [np.mean([gm10[m] for m in tdefs[t]["models"]]) for t in M.index]
    M["sub_strongest"] = [int(sm_ == max(tdefs[t]["models"], key=lambda m: gm10[m])) for t, sm_ in zip(M.index, M.sub_model)]
    M["sub_rel"] = M.sub_g - M.g_model_mean
    M["div"] = M.c - (fit_hc3.params["Intercept"] + fit_hc3.params["mean_g"] * M.mean_g)
    RM = M[M.protocol != "FREE"]
    rm = smf.ols("c ~ g_model_mean + sub_rel + C(size)+C(protocol)", RM).fit(cov_type="HC3")
    rm2 = smf.ols("c ~ g_model_mean + sub_strongest + C(size)+C(protocol)", RM).fit(cov_type="HC3")
    h2["submitter"] = dict(
        n=int(len(RM)),
        b_sub_rel=float(rm.params["sub_rel"]),
        ci=rm.conf_int().loc["sub_rel"].tolist(),
        p=float(rm.pvalues["sub_rel"]),
        b_strongest=float(rm2.params["sub_strongest"]),
        ci_s=rm2.conf_int().loc["sub_strongest"].tolist(),
        p_s=float(rm2.pvalues["sub_strongest"]),
        n_strongest=int(RM.sub_strongest.sum()),
        mean_c_strongest=float(RM[RM.sub_strongest == 1].c.mean()),
        mean_c_other=float(RM[RM.sub_strongest == 0].c.mean()),
        div_weaker=RM[RM.sub_strongest == 0]["div"].tolist(),
        div_strongest=RM[RM.sub_strongest == 1]["div"].tolist(),
    )
    h2["div_by_submitter"] = RM.groupby("sub_strongest")["div"].agg(["mean", "count"]).to_dict()
    OUT["H2"] = h2

    # Measurement invariance & factor diagnostics
    def mg_fit(Ss, ns, equal_load):
        p = Ss[0].shape[0]
        G = len(Ss)

        def unpack(th):
            i = 0
            if equal_load:
                L = [th[:p]] * G
                i = p
            else:
                L = [th[g * p : (g + 1) * p] for g in range(G)]
                i = G * p
            phi = [1.0] + ([np.exp(th[i])] if equal_load else [1.0] * (G - 1))
            i += 1 if equal_load else 0
            psi = [np.exp(th[i + g * p : i + (g + 1) * p]) for g in range(G)]
            return L, phi, psi

        def F_obj(th):
            L, phi, psi = unpack(th)
            tot = 0.0
            for g in range(G):
                Sig = phi[g] * np.outer(L[g], L[g]) + np.diag(psi[g])
                sgn, ld = np.linalg.slogdet(Sig)
                if sgn <= 0:
                    return 1e10
                tot += (ns[g] - 1) * (ld + np.trace(Ss[g] @ np.linalg.inv(Sig)) - np.linalg.slogdet(Ss[g])[1] - p)
            return tot

        best = None
        for _ in range(6):
            L0 = np.sqrt(np.diag(Ss[0])) * 0.5
            init = list(L0) if equal_load else list(L0) * G
            if equal_load:
                init += [0.0]
            for g in range(G):
                init += list(np.log(np.diag(Ss[g]) * 0.6))
            init = np.array(init) + RNG.normal(0, 0.05, len(init))
            r_ = optimize.minimize(F_obj, init, method="L-BFGS-B")
            if best is None or r_.fun < best.fun:
                best = r_
        return float(best.fun), len(best.x)

    Sh = np.cov(H[TASKS].values, rowvar=False)
    Sm = np.cov(T[~HOMm][TASKS].values, rowvar=False)
    f_conf, k_conf = mg_fit([Sh, Sm], [54, 54], False)
    f_met, k_met = mg_fit([Sh, Sm], [54, 54], True)
    lr_mi = f_met - f_conf
    df_mi = k_conf - k_met
    OUT["invariance"] = dict(
        chi2_conf=f_conf,
        chi2_metric=f_met,
        delta_chi2=lr_mi,
        df=df_mi,
        p=float(stats.chi2.sf(lr_mi, df_mi)),
        tucker_hom_mixed=tucker(R["structure_teams_homogeneous"]["ml1_loadings"], R["structure_teams_heterogeneous"]["ml1_loadings"]),
        tucker_team_solo=R["tucker_team_vs_individual"],
    )
    L_t = np.array(s_team["ml1_loadings"])
    psi_t = 1 - L_t ** 2
    Rs_sp = stats.spearmanr(T[TASKS].values).correlation
    es_sp = np.sort(np.linalg.eigvalsh(Rs_sp))[::-1]
    E_sp = np.empty((2000, 6))
    Xs = T[TASKS].values
    for b in range(2000):
        Y = np.column_stack([RNG.permutation(Xs[:, j]) for j in range(6)])
        E_sp[b] = np.sort(np.linalg.eigvalsh(stats.spearmanr(Y).correlation))[::-1]
    fdiag = dict(
        omega=float(L_t.sum() ** 2 / (L_t.sum() ** 2 + psi_t.sum())),
        H=float(1 / (1 + 1 / np.sum(L_t ** 2 / psi_t))),
        AVE=float(np.mean(L_t ** 2)),
        rmsea_90ci=rmsea_ci(s_team["ml1_fit"]["chi2"], s_team["ml1_fit"]["df"], 108),
        spearman_first_share=float(es_sp[0] / 6),
        spearman_mean_r=float(Rs_sp[iu].mean()),
        spearman_n_neg=int((Rs_sp[iu] < 0).sum()),
        spearman_pa_threshold=np.percentile(E_sp, 95, axis=0)[:2].tolist(),
        spearman_eigs=es_sp[:2].tolist(),
    )
    for nm, s_k in (("homogeneous", "structure_teams_homogeneous"), ("mixed", "structure_teams_heterogeneous"), ("solo", "structure_individuals")):
        Ls = np.array(R[s_k]["ml1_loadings"])
        ps = 1 - Ls ** 2
        fdiag["omega_" + nm] = float(Ls.sum() ** 2 / (Ls.sum() ** 2 + ps.sum()))
    OUT["factor_diag"] = fdiag

    # Nominal groups (feasible distinct condition-matched solo instances + crossed pigeonhole bootstrap)
    solo_score = {(r.agent, r.inst): r.score for r in ind.itertuples()}
    solo_tok = {(r.agent, r.inst): (r.tokens, r.out_tokens) for r in ind.itertuples()}
    solo_ans = {
        (eid.rsplit("-", 1)[0], items[d["item_id"]]["inst"]): extract_json(d["final_text"] or "")
        for eid, d in raw.items()
        if d["spec"]["kind"] == "solo"
    }
    team_rows = S[S.kind == "team"].set_index(["team_id", "inst"])
    neutral = {m: sorted(IW[(IW.model == m) & (IW.persona == "N")].index) for m in MODELS}
    persona_agent = {(r.model, r.persona): a for a, r in IW.iterrows() if r.persona != "N"}
    rng_nom = random.Random(11)
    inst_item = {items[k]["inst"]: k for k in items}
    NR = []
    for tid in T.index:
        t = tdefs[tid]
        mems = list(zip(t["models"], t["personas"]))
        nneu = collections.Counter(m for m, p in mems if p == "N")
        feasible = all(v <= 2 for v in nneu.values())
        used = collections.Counter()
        agents = []
        for m, p in mems:
            if p != "N":
                agents.append(persona_agent[(m, p)])
            else:
                agents.append(neutral[m][used[m] % 2])
                used[m] += 1
        for inst in TASKS + ["CRIT"]:
            item = items[inst_item[inst]]
            exp_ = float(
                np.mean(
                    [
                        solo_score[(persona_agent[(m, p)], inst)]
                        if p != "N"
                        else np.mean([solo_score[(a, inst)] for a in neutral[m]])
                        for m, p in mems
                    ]
                )
            )
            uniq = list(dict.fromkeys(agents))
            sc_u = [solo_score[(a, inst)] for a in uniq]
            agg = aggregate_nominal(inst, item, [solo_ans[(a, inst)] for a in uniq], rng_nom)
            tr_r = team_rows.loc[(tid, inst)]
            NR.append(
                dict(
                    team_id=tid,
                    inst=inst,
                    arm=t["arm"],
                    size=t["size"],
                    feasible=feasible,
                    n_distinct=len(uniq),
                    team=float(T.loc[tid, inst]),
                    expected=exp_,
                    best=float(max(sc_u)),
                    pooled=float(SCORE[inst](item, agg)) if agg is not None else np.nan,
                    nom_tokens=int(sum(solo_tok[(a, inst)][0] for a in agents)),
                    nom_out=int(sum(solo_tok[(a, inst)][1] for a in agents)),
                    team_tokens=int(tr_r.tokens),
                    team_out=int(tr_r.out_tokens),
                    agents="|".join(agents),
                )
            )
    NOM = pd.DataFrame(NR)
    NOM.to_csv(out_dir / "nominal_groups.csv", index=False)

    solo_agents = sorted(IW.index)
    spos = {a: i for i, a in enumerate(solo_agents)}
    team_ids = list(T.index)
    tpos = {t: i for i, t in enumerate(team_ids)}

    def pig_ci(df, col, nb=4000):
        d_arr = (df.team - df[col]).values
        ti = np.array([tpos[t] for t in df.team_id])
        ag_rows = [[spos[a] for a in s.split("|")] for s in df.agents]
        # Build sparse indicator matrix M_ag (len(df) x len(solo_agents)) with row mean weights
        M_ag = np.zeros((len(df), len(solo_agents)), dtype=float)
        for i_r, a_list in enumerate(ag_rows):
            inv_k = 1.0 / len(a_list)
            for a_i in a_list:
                M_ag[i_r, a_i] += inv_k
        WT = RNG.multinomial(len(team_ids), np.ones(len(team_ids)) / len(team_ids), size=nb)
        WS = RNG.multinomial(len(solo_agents), np.ones(len(solo_agents)) / len(solo_agents), size=nb)
        W = WT[:, ti] * (WS @ M_ag.T)
        denom = W.sum(axis=1)
        valid = denom > 0
        est = (W[valid] @ d_arr) / denom[valid]
        return np.percentile(est, [2.5, 97.5]).tolist()

    def team_ci(d_arr, nb=4000):
        d_arr = np.asarray(d_arr, float)
        return np.percentile([RNG.choice(d_arr, len(d_arr)).mean() for _ in range(nb)], [2.5, 97.5]).tolist()

    nomsum = {}
    for inst in TASKS + ["CRIT"]:
        for col in ("expected", "best", "pooled"):
            sub = NOM[NOM.inst == inst] if col == "expected" else NOM[(NOM.inst == inst) & NOM.feasible]
            sub = sub.dropna(subset=[col])
            if len(sub) == 0:
                continue
            d_arr = (sub.team - sub[col]).values
            nomsum[f"{inst}|{col}"] = dict(
                n=int(len(sub)),
                mean=float(d_arr.mean()),
                ci_team=team_ci(d_arr),
                ci_crossed=pig_ci(sub, col),
                win=int((d_arr > 1e-9).sum()),
                tie=int((abs(d_arr) <= 1e-9).sum()),
                loss=int((d_arr < -1e-9).sum()),
                p_wilcoxon=float(stats.wilcoxon(d_arr).pvalue) if (d_arr != 0).any() else 1.0,
            )
    OUT["nominal_task"] = nomsum

    compsum = {}
    for lab, tlist in (("common5", COMMON), ("all6", TASKS), ("NEG", ["NEG"]), ("CRIT", ["CRIT"])):
        for col in ("expected", "best"):
            for arm in ("all", "homogeneous", "heterogeneous"):
                sub = NOM if col == "expected" else NOM[NOM.feasible]
                if arm != "all":
                    sub = sub[sub.arm == arm]
                s_g = sub[sub.inst.isin(tlist)].groupby("team_id").agg(team=("team", "mean"), refc=(col, "mean"), agents=("agents", "first")).reset_index()
                d_arr = (s_g.team - s_g.refc).values
                compsum[f"{lab}|{col}|{arm}"] = dict(
                    n=int(len(d_arr)),
                    mean=float(d_arr.mean()),
                    ci_team=team_ci(d_arr),
                    ci_crossed=pig_ci(s_g, "refc"),
                    p_wilcoxon=float(stats.wilcoxon(d_arr).pvalue),
                    win=int((d_arr > 1e-9).sum()),
                    tie=int((abs(d_arr) <= 1e-9).sum()),
                    loss=int((d_arr < -1e-9).sum()),
                )
    OUT["nominal_composite"] = compsum

    bs1 = []
    for _, g_df in NOM[NOM.feasible & NOM.inst.isin(TASKS)].groupby("team_id"):
        ags = list(dict.fromkeys(g_df.agents.iloc[0].split("|")))
        best_s = max(np.mean([solo_score[(a, i)] for i in TASKS]) for a in ags)
        bs1.append(float(g_df.team.mean() - best_s))
    OUT["nominal_best_single_member"] = dict(mean=float(np.mean(bs1)), ci=team_ci(bs1), n=len(bs1))

    # Transcript audits: negotiation, scheduling, truncation, recovery calls
    neg_item = items[inst_item["NEG"]]
    tr_neg = neg_item["truth"]
    stake = list(tr_neg["pay"].keys())

    def neg_eval(ans):
        if not isinstance(ans, dict):
            return dict(parsed=False, feasible=False, joint=np.nan)
        choice = []
        for i, iss in enumerate(tr_neg["issues"]):
            v = None
            for k, val in ans.items():
                if norm(k) == norm(iss) or norm(iss).startswith(norm(k)[:5]):
                    v = val
            if v is None:
                return dict(parsed=True, feasible=False, joint=np.nan, incomplete=True)
            try:
                choice.append(tr_neg["optnames"][i].index(str(v).strip().upper()))
            except ValueError:
                return dict(parsed=True, feasible=False, joint=np.nan, incomplete=True)
        tot = {s: sum(tr_neg["pay"][s][i][o] for i, o in enumerate(choice)) for s in stake}
        forb = any(choice[a] == b and choice[c] == d for a, b, c, d in tr_neg["incompat"])
        meet = all(tot[s] >= tr_neg["res"][s] for s in stake)
        return dict(parsed=True, feasible=(not forb) and meet, joint=sum(tot.values()), forbidden=forb, minima_met=meet)

    pat_neg = re.compile(r"([A-Z]{3}-[1-4])\s*[=:]?\s*\(?\s*(\d+)")
    NEGA = []
    for eid, d in raw.items():
        sp = d["spec"]
        it = items[d["item_id"]]
        if it["inst"] != "NEG":
            continue
        ev = neg_eval(extract_json(d["final_text"] or ""))
        row = dict(eid=eid, kind=sp["kind"], arm=sp.get("arm", ""), **ev)
        if sp["kind"] == "team":
            n = len(sp["models"])
            parts = [[] for _ in range(n)]
            for i, u in enumerate(it["private_units"]):
                parts[i % n].append(u)
            sub_m = d["calls"][-1]["member"]
            disc = [c for c in d["calls"] if c["tag"] not in ("final", "finalize")]
            trans = []
            for k in range(n):
                if k == sub_m:
                    continue
                txt = " ".join((c.get("text") or "") for c in disc if c["member"] == k)
                found = {(o, int(v)) for o, v in pat_neg.findall(txt.upper())}
                for u in parts[k]:
                    ent = {(o, int(v)) for o, v in re.findall(r"([A-Z]{3}-[1-4]) = (\d+)", u)}
                    trans.append(len(ent & found) / len(ent))
            row.update(
                size=n,
                protocol=sp["protocol"],
                trans_frac=float(np.mean(trans)) if trans else np.nan,
                n_tables_offsub=len(trans),
                disc_trunc=float(np.mean([c.get("stop") == "max_tokens" for c in disc])) if disc else np.nan,
            )
        NEGA.append(row)
    NEGA = pd.DataFrame(NEGA)
    NEGA["score"] = NEGA.eid.map(S.set_index("eid").score)
    NEGA.to_csv(out_dir / "negotiation_audit.csv", index=False)
    sm_n = NEGA[NEGA.kind == "solo"]
    tm_n = NEGA[(NEGA.kind == "team") & NEGA.arm.isin(["homogeneous", "heterogeneous"])].copy()
    tm_n["full"] = tm_n.trans_frac >= 0.999
    lg_n = smf.logit("feasible ~ trans_frac + C(size) + C(protocol)", tm_n.assign(feasible=tm_n.feasible.astype(int))).fit(disp=0)
    OUT["neg_audit"] = dict(
        solo_feasible=float(sm_n.feasible.mean()),
        team_feasible=float(tm_n.feasible.mean()),
        solo_score_given_feasible=float(sm_n[sm_n.feasible].score.mean()),
        team_score_given_feasible=float(tm_n[tm_n.feasible].score.mean()),
        solo_above_median_given_feasible=float((sm_n[sm_n.feasible].score > 0).mean()),
        team_above_median_given_feasible=float((tm_n[tm_n.feasible].score > 0).mean()),
        team_forbidden=float(tm_n.forbidden.fillna(False).mean()),
        team_minima_failed=float((tm_n.minima_met == False).mean()),
        team_trans_mean=float(tm_n.trans_frac.mean()),
        team_trans_full=float((tm_n.trans_frac >= 0.999).mean()),
        team_disc_trunc=float(tm_n.disc_trunc.mean()),
        n_team=int(len(tm_n)),
        n_solo=int(len(sm_n)),
        logit_feasible_trans=dict(b=float(lg_n.params["trans_frac"]), p=float(lg_n.pvalues["trans_frac"])),
        by_full_transmission=tm_n.groupby("full").agg(n=("eid", "count"), feas=("feasible", "mean"), score=("score", "mean")).to_dict(),
    )

    TR = [
        dict(inst=items[d["item_id"]]["inst"], model=c["model"], trunc=c.get("stop") == "max_tokens")
        for d in raw.values()
        if d["spec"]["kind"] == "team" and d["spec"].get("arm") in ("homogeneous", "heterogeneous")
        for c in d["calls"]
        if c["tag"] not in ("final", "finalize")
    ]
    TR_df = pd.DataFrame(TR)
    OUT["turn_trunc_by_task"] = TR_df.groupby("inst").trunc.mean().to_dict()
    OUT["turn_trunc_by_model"] = {MLAB[k]: float(v) for k, v in TR_df.groupby("model").trunc.mean().items()}
    OUT["turn_trunc_overall"] = float(TR_df.trunc.mean())

    tokpat = re.compile(r"(M\d+|Mon|Tue|Wed|Thu|Fri|\d{1,2}:\d{2}|projector|large|small)", re.I)
    CA = []
    for eid, d in raw.items():
        sp = d["spec"]
        it = items[d["item_id"]]
        if it["inst"] != "CRIT" or sp["kind"] != "team" or sp.get("arm") not in ("homogeneous", "heterogeneous"):
            continue
        n = len(sp["models"])
        parts = [[] for _ in range(n)]
        for i, u in enumerate(it["private_units"]):
            parts[i % n].append(u)
        sub_m = d["calls"][-1]["member"]
        disc = [c for c in d["calls"] if c["tag"] not in ("final", "finalize")]
        fr = []
        for k in range(n):
            if k == sub_m:
                continue
            txt = " ".join((c.get("text") or "") for c in disc if c["member"] == k).lower()
            for u in parts[k]:
                toks_u = {x.lower() for x in tokpat.findall(u)}
                fr.append(all(re.search(r"\b" + re.escape(x) + r"\b", txt) for x in toks_u))
        CA.append(dict(eid=eid, trans=float(np.mean(fr)) if fr else np.nan, score=float(S.set_index("eid").score[eid])))
    CA_df = pd.DataFrame(CA)
    rho_c = stats.spearmanr(CA_df.trans, CA_df.score, nan_policy="omit")
    OUT["crit_audit"] = dict(trans_mean=float(CA_df.trans.mean()), rho_trans_score=float(rho_c[0]), p=float(rho_c[1]))

    FZ = pd.DataFrame(
        [
            dict(
                eid=eid,
                kind=d["spec"]["kind"],
                arm=d["spec"].get("arm", "solo"),
                inst=items[d["item_id"]]["inst"],
                model=d["spec"].get("model") or ("mixed" if len(set(d["spec"]["models"])) > 1 else d["spec"]["models"][0]),
                team_id=d["spec"].get("team_id", ""),
                finalize=int(any(c["tag"] == "finalize" for c in d["calls"])),
                n_final=sum(c["tag"] == "finalize" for c in d["calls"]),
            )
            for eid, d in raw.items()
        ]
    )
    fz_model = FZ[FZ.model != "mixed"].pivot_table(index="model", columns="kind", values="finalize")
    fz_model.index = [MLAB[m] for m in fz_model.index]
    T["fin_share"] = FZ[(FZ.kind == "team") & FZ.inst.isin(TASKS)].groupby("team_id").finalize.mean().reindex(T.index).values
    H = T[HOMm].copy()
    s1 = smf.ols("c ~ C(model) + fin_share", H).fit()
    s0 = smf.ols("fin_share ~ C(model)", H).fit()
    s4 = smf.ols("CRIT ~ c + mean_g + max_g + fin_share", T).fit()
    s40 = smf.ols("CRIT ~ mean_g + max_g + fin_share", T).fit()
    OUT["finalize"] = dict(
        total_calls=int(FZ.n_final.sum()),
        episodes=int(FZ.finalize.sum()),
        by_kind=FZ.groupby("kind").finalize.mean().to_dict(),
        by_task=FZ.pivot_table(index="inst", columns="kind", values="finalize").round(4).to_dict(),
        by_model=fz_model.round(4).to_dict(),
        by_arm=FZ.groupby("arm").finalize.mean().round(4).to_dict(),
        sens=dict(
            eta2_model_fin=float(s0.rsquared),
            b_fin_given_model=float(s1.params["fin_share"]),
            p_fin=float(s1.pvalues["fin_share"]),
            eta2_model_partial_with_fin=float(1 - s1.ssr / smf.ols("c ~ fin_share", H).fit().ssr),
            dR2_c_given_fin=float(s4.rsquared - s40.rsquared),
            p_dR2=float(s4.compare_f_test(s40)[1]),
            r_c_fin=float(np.corrcoef(T.c, T.fin_share)[0, 1]),
        ),
    )

    # H3: discussion-only equality, ToM decomposition, shortcut audits
    eq_map = collections.defaultdict(list)
    for d in raw.values():
        sp = d["spec"]
        if sp["kind"] != "team" or items[d["item_id"]]["inst"] not in TASKS:
            continue
        n = len(sp["models"])
        wd, wa = [0] * n, [0] * n
        for c in d["calls"]:
            k = c["member"]
            nw = len((c.get("text") or "").split())
            wa[k] += nw
            if c["tag"] not in ("final", "finalize"):
                wd[k] += nw
        eq_map[sp["team_id"]].append((1 - gini(wd), 1 - gini(wd) * n / (n - 1), 1 - gini(wa) * n / (n - 1)))
    for tid in T.index:
        arr_e = np.array(eq_map[tid]).mean(0)
        T.loc[tid, "eq_disc"] = arr_e[0]
        T.loc[tid, "eq_disc_corr"] = arr_e[1]
        T.loc[tid, "eq_all_corr"] = arr_e[2]

    Z = T.copy()
    for v in ("c", "mean_tom", "equality", "mean_g", "eq_disc", "eq_disc_corr", "eq_all_corr"):
        Z[v] = zstd(Z[v])
    m3_p = smf.ols("c ~ mean_tom + equality + mean_g + C(size) + C(protocol) + persona_on", Z).fit(cov_type="HC3")
    alt_eq = {}
    for ev in ("equality", "eq_all_corr", "eq_disc", "eq_disc_corr"):
        m_a = smf.ols(f"c ~ mean_tom + {ev} + mean_g + C(size) + C(protocol) + persona_on + C(arm)", Z).fit(cov_type="HC3")
        m_h = smf.ols(f"c ~ mean_tom + {ev} + mean_g + C(size) + C(protocol) + persona_on", Z[~HOMm]).fit(cov_type="HC3")
        m_i = smf.ols(f"c ~ mean_tom + {ev}*C(arm) + mean_g + C(size) + C(protocol) + persona_on", Z).fit(cov_type="HC3")
        alt_eq[ev] = dict(
            r=float(np.corrcoef(T.c, T[ev])[0, 1]),
            b=float(m_a.params[ev]),
            p=float(m_a.pvalues[ev]),
            b_mixed=float(m_h.params[ev]),
            p_mixed=float(m_h.pvalues[ev]),
            b_tom_mixed=float(m_h.params["mean_tom"]),
            p_tom_mixed=float(m_h.pvalues["mean_tom"]),
            b_inter=float(m_i.params[f"{ev}:C(arm)[T.homogeneous]"]),
            p_inter=float(m_i.pvalues[f"{ev}:C(arm)[T.homogeneous]"]),
            sd=float(T[ev].std()),
            rng=[float(T[ev].min()), float(T[ev].max())],
            mixed_g=[float(m_h.params["mean_g"]), float(m_h.pvalues["mean_g"])],
            R2_mixed=float(m_h.rsquared),
        )
    tom_model = IW.groupby("model").TOM.mean()
    g_model = IW.groupby("model").g.mean()
    T["tom_model"] = [np.mean([tom_model[m] for m in tdefs[t]["models"]]) for t in T.index]
    T["g_model"] = [np.mean([g_model[m] for m in tdefs[t]["models"]]) for t in T.index]
    T["tom_dev"] = T.mean_tom - T.tom_model
    T["g_dev"] = T.mean_g - T.g_model
    md = smf.ols("c ~ tom_model + tom_dev + g_model + g_dev + C(size) + C(protocol) + persona_on + C(arm)", T).fit(cov_type="HC3")
    mf = smf.ols("c ~ tom_dev + g_dev + eq_disc + " + " + ".join(wcols[1:]) + " + C(size)+C(protocol)+persona_on+het", T).fit(cov_type="HC3")
    mtc = pd.DataFrame(dict(tom=tom_model, g=g_model, c=H.groupby("model").c.mean()))
    r6 = float(np.corrcoef(mtc.tom, mtc.c)[0, 1])
    z6 = np.arctanh(r6)
    se6 = 1 / np.sqrt(3)
    OUT["H3"] = dict(
        wald_chi2=R["H3_core"]["wald_chi2"],
        wald_chi2_p=R["H3_core"]["wald_chi2_p"],
        wald_F=R["H3_core"]["wald_F"],
        wald_F_p=R["H3_core"]["wald_F_p"],
        wald_F_df=[2, int(m3z.df_resid)],
        coef={k: [float(m3z.params[k]), float(m3z.bse[k]), float(m3z.pvalues[k])] for k in ("mean_tom", "equality", "mean_g")},
        planned_no_arm={k: [float(m3_p.params[k]), float(m3_p.bse[k]), float(m3_p.pvalues[k])] for k in ("mean_tom", "equality", "mean_g")},
        planned_no_arm_wald=float(m3_p.wald_test("mean_tom = 0, equality = 0", scalar=True, use_f=False).pvalue),
        equality_variants=alt_eq,
        decomp={k: [float(md.params[k]), float(md.conf_int().loc[k, 0]), float(md.conf_int().loc[k, 1]), float(md.pvalues[k])] for k in ("tom_model", "tom_dev", "g_model", "g_dev")},
        decomp_sd=dict(tom_model=float(T.tom_model.std()), tom_dev=float(T.tom_dev.std()), g_model=float(T.g_model.std()), g_dev=float(T.g_dev.std())),
        decomp_perSD={k: float(md.params[k] * T[k].std()) for k in ("tom_model", "tom_dev", "g_model", "g_dev")},
        composition_FE={k: [float(mf.params[k]), float(mf.bse[k]), float(mf.pvalues[k])] for k in ("tom_dev", "g_dev", "eq_disc")},
        model_level_r_tom_c=dict(r=r6, ci=np.tanh([z6 - 1.96 * se6, z6 + 1.96 * se6]).tolist(), r_tom_g=float(np.corrcoef(mtc.tom, mtc.g)[0, 1])),
    )

    # ToM & Matrix shortcut checks
    tom_it = items[inst_item["TOM"]]
    story = tom_it["shared"]
    ev_txt = re.search(r"Story: (.*?)\nQuestions", story, re.S).group(1)
    qs_tom = re.findall(r"q(\d)\. (.*?)\n", story + "\n")
    loc, present, dep, timeline = None, set(), {}, []
    for i, s_sent in enumerate([s.strip() for s in ev_txt.split(".") if s.strip()]):
        m_re = re.match(r"(.+) are in a room", s_sent)
        if m_re:
            present = {x.strip() for x in m_re.group(1).replace(" and ", ", ").split(",")}
            continue
        m_re = re.match(r"There is a marble in the (.+)", s_sent)
        if m_re:
            loc = m_re.group(1)
            timeline.append((i, loc, set(present)))
            continue
        m_re = re.match(r"(\w+) moves the marble to the (.+)", s_sent)
        if m_re:
            loc = m_re.group(2)
            timeline.append((i, loc, set(present)))
            continue
        m_re = re.match(r"(\w+) leaves the room", s_sent)
        if m_re:
            present.discard(m_re.group(1))
            dep[m_re.group(1)] = i
            continue
        m_re = re.match(r"(\w+) enters the room", s_sent)
        if m_re:
            present.add(m_re.group(1))
            dep.pop(m_re.group(1), None)
    qres = []
    for qn, qtxt in qs_tom:
        names = re.findall(r"\b([A-Z][a-z]+) think", qtxt)
        t_dep = min(dep.get(n_, 10**6) for n_ in names)
        sc_ans = [l_ for i_, l_, _ in timeline if i_ < t_dep][-1]
        rl_ans = [l_ for _, l_, pr_ in timeline if all(n_ in pr_ for n_ in names)][-1]
        key_a = tom_it["truth"]["answers"][int(qn) - 1]
        qres.append(dict(q=int(qn), order=len(names), key=key_a, rule=rl_ans, shortcut=sc_ans, rule_ok=rl_ans.lower() == key_a.lower(), short_ok=sc_ans.lower() == key_a.lower()))
    acc_tom = []
    for d in raw.values():
        if d["spec"]["kind"] != "solo" or items[d["item_id"]]["inst"] != "TOM":
            continue
        a_d = extract_json(d["final_text"] or "")
        a_d = a_d if isinstance(a_d, dict) else {}
        for j, k_a in enumerate(tom_it["truth"]["answers"]):
            acc_tom.append(dict(model=MLAB[d["spec"]["model"]], q=j + 1, ok=norm(a_d.get(f"q{j + 1}", "")) == norm(k_a)))
    OUT["tom_items"] = dict(
        per_question=qres,
        acc_by_model=pd.DataFrame(acc_tom).pivot_table(index="model", columns="q", values="ok").round(3).to_dict(),
        shortcut_correct=sum(x["short_ok"] for x in qres),
        rule_correct=sum(x["rule_ok"] for x in qres),
    )

    mat_it = items[inst_item["MAT"]]
    blocks = re.findall(r"Options: (.*?)\n", mat_it["shared"] + "\n")
    picks = []
    for blk, key_m in zip(blocks, mat_it["truth"]["keys"]):
        opts = dict(re.findall(r"\(([A-H])\) ([^;]+)", blk))
        P_opt = {}
        for ltr, val in opts.items():
            w = val.strip().split()
            sh_w = " ".join(w[4:])
            P_opt[ltr] = (w[0], w[1], w[2], w[3], sh_w.rstrip("s") if not sh_w.endswith("ss") else sh_w)
        modal = tuple(collections.Counter(P_opt[L][a] for L in P_opt).most_common(1)[0][0] for a in range(5))
        pk = [L for L in P_opt if P_opt[L] == modal]
        picks.append([pk[0] if pk else None, key_m])
    OUT["matrix_shortcut"] = dict(recovered=sum(p == k for p, k in picks), n=len(picks), picks=picks)

    # H4: criterion validity sensitivity & alternative controls
    crit_sc = S[(S.kind == "team") & (S.inst == "CRIT")].set_index("team_id")
    T["crit_parsed"] = crit_sc.loc[T.index, "parsed"].values
    H = T[HOMm].copy()
    M = T[~HOMm].copy()

    def wm_r(df):
        a = df.c - df.groupby("model").c.transform("mean")
        b = df.CRIT - df.groupby("model").CRIT.transform("mean")
        return float(np.corrcoef(a, b)[0, 1])

    bs_w = []
    c_h = H.c.values
    cr_h = H.CRIT.values
    grp_hi = [np.where(H.model.values == m)[0] for m in MODELS]
    for _ in range(5000):
        idx = np.concatenate([RNG.choice(g, len(g)) for g in grp_hi])
        ca_b = c_h[idx].reshape(6, 9)
        cb_b = cr_h[idx].reshape(6, 9)
        ca_c = (ca_b - ca_b.mean(axis=1, keepdims=True)).ravel()
        cb_c = (cb_b - cb_b.mean(axis=1, keepdims=True)).ravel()
        if ca_c.std() > 0 and cb_c.std() > 0:
            bs_w.append(float(np.corrcoef(ca_c, cb_c)[0, 1]))
    f0 = " + ".join(wcols[1:])
    T["ew_member"], T["ew_max"] = member_vals(ew(IW[TASKS].values))
    T["crit_member"], T["crit_max"] = member_vals(IW.CRIT.values)
    T["g_model_mean"] = [np.mean([gm10[m] for m in tdefs[t]["models"]]) for t in T.index]
    T["g_model_max"] = [max(gm10[m] for m in tdefs[t]["models"]) for t in T.index]
    T["c_noNEG"] = fscore(T[[t for t in TASKS if t != "NEG"]].values)[0]
    T["c_noGEN"] = c5
    alt_h4 = {}
    for lab, ctrl in (
        ("mean+max member g (pre-specified)", "mean_g + max_g"),
        ("equal-weight solo composite", "ew_member + ew_max"),
        ("model-average solo g", "g_model_mean + g_model_max"),
        ("members solo scheduling score", "crit_member + crit_max"),
        ("all of the above", "mean_g + max_g + ew_member + ew_max + crit_member + crit_max"),
        ("composition weights + design", f0 + " + het + C(size)+C(protocol)+persona_on"),
    ):
        for cv in ("c", "c_noNEG", "c_noGEN"):
            b0 = smf.ols(f"CRIT ~ {ctrl}", T).fit()
            b1 = smf.ols(f"CRIT ~ {cv} + {ctrl}", T).fit()
            alt_h4[f"{lab}|{cv}"] = dict(R2_base=float(b0.rsquared), dR2=float(b1.rsquared - b0.rsquared), p=float(b1.compare_f_test(b0)[1]))
    ok_p = T[T.crit_parsed == 1]
    mg_p = smf.ols("CRIT ~ mean_g + max_g", ok_p).fit()
    mcg_p = smf.ols("CRIT ~ c + mean_g + max_g", ok_p).fit()
    OUT["H4"] = dict(
        within_r=wm_r(H),
        within_r_ci=np.nanpercentile(bs_w, [2.5, 97.5]).tolist(),
        within_r_excl_parsefail=wm_r(H[H.crit_parsed == 1]),
        within_r_excl_zeros=wm_r(H[H.CRIT > 0]),
        within_r_lomo={MLAB[m]: wm_r(H[H.model != m]) for m in MODELS},
        r_hom=list(rci(H.c, H.CRIT)),
        r_het=list(rci(M.c, M.CRIT)),
        parsed_only=dict(n=int(len(ok_p)), r=float(np.corrcoef(ok_p.c, ok_p.CRIT)[0, 1]), dR2=float(mcg_p.rsquared - mg_p.rsquared), p=float(mcg_p.compare_f_test(mg_p)[1])),
        alt_controls=alt_h4,
        HC3_p_c=float(smf.ols("CRIT ~ c + mean_g + max_g", T).fit(cov_type="HC3").pvalues["c"]),
    )

    # Holm correction (two-sided primary tests)
    prim_p = dict(H1=h1["p"], H2=h2["t_test"]["p_two"], H3=OUT["H3"]["wald_chi2_p"], H4=R["H4_core"]["p"])
    order_h = sorted(prim_p, key=prim_p.get)
    adj_h, run_h = {}, 0.0
    for i, k in enumerate(order_h):
        run_h = max(run_h, min(1.0, (len(order_h) - i) * prim_p[k]))
        adj_h[k] = run_h
    OUT["holm_two_sided"] = dict(raw=prim_p, adjusted=adj_h)

    # Residualized retest, LOO table, model-specific interaction gain
    RT_df["exp"] = [np.mean([homc[m] for m in tdefs[o]["models"]]) for o in RT_df.original]
    RT_df["r1"] = RT_df.c_original - RT_df.exp
    RT_df["r2"] = RT_df.c_retest - RT_df.exp
    OUT["reliability"] = dict(retest_c=RT_dict["c"], retest_resid=list(rci(RT_df.r1, RT_df.r2)), n=int(len(RT_df)))

    loo = {}
    for t_ in TASKS:
        keep = [x for x in TASKS if x != t_]
        ck, _, _ = fscore(T[keep].values)
        gk, _, _ = fscore(IW[keep].values)
        s_lo = suite(ck, gk, f"drop {t_}", keep)
        s_lo["first_share"] = float(eigs(T[keep].values)[0] / 5)
        loo[t_] = s_lo
    OUT["loo_table"] = loo

    NG = NOM[NOM.arm == "homogeneous"].copy()
    NG["model"] = NG.team_id.map(T.model)
    NG["gain"] = NG.team - NG.expected
    gain = NG.pivot_table(index="model", columns="inst", values="gain")
    gain.index = [MLAB[m] for m in gain.index]
    gc = NG[NG.inst.isin(COMMON)].groupby("team_id").agg(gain=("gain", "mean"), model=("model", "first"))
    an_g = smf.ols("gain ~ C(model)", gc).fit()
    gcm = {MLAB[k]: float(v) for k, v in gc.groupby("model").gain.mean().items()}
    mdev = mm_lab["dev_from_g10_line"]
    # Leave-one-task-out cross-task check (eliminates shared-task scoring between c-residual and teaming gain)
    loto_gain = {}
    for held in COMMON:
        keep_t = [x for x in TASKS if x != held]
        ck_h, _, _ = fscore(T[keep_t].values)
        gk_h, _, _ = fscore(IW[keep_t].values)
        hc_m = pd.Series(ck_h, index=T.index)[HOMm].groupby(T.loc[HOMm, "model"]).mean()
        sg_m = pd.Series(gk_h, index=IW.index).groupby(IW["model"]).mean()
        df6 = pd.DataFrame({"c": hc_m, "g": sg_m.reindex(hc_m.index)})
        fit6 = smf.ols("c ~ g", df6).fit()
        res6 = df6["c"] - fit6.predict(df6)
        res6.index = [MLAB[m] for m in res6.index]
        loto_gain[held] = float(np.corrcoef(res6.values, gain.loc[res6.index, held].values)[0, 1])
    OUT["interaction_gain"] = dict(
        by_model_task=gain.round(4).to_dict("index"),
        common5_by_model=gcm,
        F=float(an_g.fvalue),
        p=float(an_g.f_pvalue),
        eta2=float(an_g.rsquared),
        r_gain_vs_c_dev=float(np.corrcoef([gcm[k] for k in mdev.index], mdev.values)[0, 1]),
        leave_one_task_out=loto_gain,
        leave_one_task_out_median=float(np.median(list(loto_gain.values()))),
    )

    # Pilot records, gateway preamble, and net token accounting
    pil = [json.loads(l) for l in (data_dir / "pilot" / "raw_pilot.jsonl").open(encoding="utf-8") if l.strip()]
    pitems = {it["iid"]: it for it in json.loads((data_dir / "pilot" / "items_pilot_all.json").read_text(encoding="utf-8"))}
    s45 = [
        dict(eid=d["spec"]["eid"], kind=d["spec"]["kind"], err=bool(c.get("err")))
        for d in pil
        for c in d["calls"]
        if "sonnet-4-5" in str(c.get("model") or d["spec"].get("model")) and pitems.get(d["item_id"], {}).get("inst") == "NEG"
    ]
    S45 = pd.DataFrame(s45)
    pr_rows = []
    for d in raw.values():
        if d["spec"]["kind"] != "solo":
            continue
        u = d["calls"][0].get("usage") or {}
        inp = sum(int(u.get(k) or 0) for k in ("input_tokens", "cache_read_input_tokens", "cache_creation_input_tokens"))
        it = items[d["item_id"]]
        chars = len(it["shared"]) + sum(len(x) for x in (it.get("private_units") or [])) + len(it["fmt"])
        pr_rows.append(dict(model=d["spec"]["model"], inp=inp, chars=chars))
    PR = pd.DataFrame(pr_rows)
    fitp = smf.ols("inp ~ chars + C(model)", PR).fit()
    icpt = {m: float(fitp.params["Intercept"] + fitp.params.get(f"C(model)[T.{m}]", 0.0)) for m in MODELS}

    def ep_tok(d):
        tot = out_t = pre = 0.0
        for c in d["calls"]:
            u = c.get("usage") or {}
            inp = sum(int(u.get(k) or 0) for k in ("input_tokens", "cache_read_input_tokens", "cache_creation_input_tokens"))
            o = int(u.get("output_tokens") or 0)
            tot += inp + o
            out_t += o
            pre += icpt.get(c.get("model"), 3745.0)
        return tot, out_t, pre

    E_tok = pd.DataFrame(
        [
            dict(
                eid=eid,
                kind=d["spec"]["kind"],
                arm=d["spec"].get("arm", "solo"),
                inst=items[d["item_id"]]["inst"],
                size=len(d["spec"].get("models", [1])),
                **dict(zip(("tot", "out", "pre"), ep_tok(d))),
            )
            for eid, d in raw.items()
        ]
    )
    E_tok["net"] = E_tok.tot - E_tok.pre
    sel_t = E_tok.inst.isin(TASKS) & ((E_tok.kind == "solo") | E_tok.arm.isin(["homogeneous", "heterogeneous"]))
    tb = E_tok[sel_t].groupby("kind")[["tot", "out", "pre", "net"]].mean()
    ag_net = {(eid.rsplit("-", 1)[0], items[d["item_id"]]["inst"]): ep_tok(d) for eid, d in raw.items() if d["spec"]["kind"] == "solo"}
    Ei = E_tok.set_index("eid")
    nn = [sum(ag_net[(a, r_.inst)][0] - ag_net[(a, r_.inst)][2] for a in r_.agents.split("|")) for r_ in NOM[NOM.inst.isin(TASKS)].itertuples()]
    tn = [Ei.loc[f"{r_.team_id}-{r_.inst}", "net"] for r_ in NOM[NOM.inst.isin(TASKS)].itertuples()]
    OUT["tokens_net"] = dict(
        preamble_intercept_by_model={MLAB[m]: round(v, 1) for m, v in icpt.items()},
        preamble_share_total=float(E_tok.pre.sum() / E_tok.tot.sum()),
        team_solo_ratio_total=float(tb.loc["team", "tot"] / tb.loc["solo", "tot"]),
        team_solo_ratio_net=float(tb.loc["team", "net"] / tb.loc["solo", "net"]),
        team_solo_ratio_out=float(tb.loc["team", "out"] / tb.loc["solo", "out"]),
        team_nominal_ratio_net=float(np.sum(tn) / np.sum(nn)),
        s45_neg_calls=int(len(S45)),
        s45_neg_refusals=int(S45.err.sum()),
    )

    T.to_csv(out_dir / "teams_main.csv")
    payload = dict(core=R, full=OUT)
    (out_dir / "study1_results_full.json").write_text(
        json.dumps(clean_keys(payload), indent=1, default=json_default), encoding="utf-8"
    )
    print(f"[Stage 2] Saved all reproduced tables and JSON summary to {out_dir}")
    print(
        f"Headline check: PC1={100*R['structure_teams']['first_share']:.1f}%, "
        f"H1 eta2={OUT['H1']['eta2']:.3f} (omega2={OUT['H1']['omega2']:.3f}), "
        f"H2 div={OUT['H2']['point']:.3f} (p_fixed={OUT['H2']['t_test']['p_two']:.4f}, p_both={OUT['H2']['boot']['B_both_arms']['p_two']:.3f}), "
        f"H3 chi2={OUT['H3']['wald_chi2']:.1f}, H4 r={R['H4_core']['r_c_crit']:.3f} dR2={R['H4_core']['dR2']:.3f}"
    )


if __name__ == "__main__":
    main()
