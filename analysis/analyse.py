"""analyse.py - registered contrasts on the automatically scored runs (Python 3 + numpy/scipy only).

H1-H3: correct outcome on validated variants, paired by instance. Primary estimate: random-intercept logistic
model (requirement) with application as fixed effect, fitted by maximum likelihood with Gauss-Hermite
quadrature on the two approaches of each contrast. Registered fallback when the model cannot be estimated
(e.g. complete separation): exact one-sided McNemar test on the paired instances. Holm across H1-H3
(H4, H5 not evaluable without human labels / severity ground truth).
"""
import csv, json, math, sys, collections
import numpy as np
from scipy import optimize, stats, special

R = list(csv.DictReader(open(sys.argv[1], encoding="utf-8")))
P = [r for r in R if r["repetition"] == "0"]
out = {}

def mcnemar(a, b, subset):
    A = {(r["version"], r["bug"]): int(r["correct"]) for r in subset if r["condition"] == a}
    B = {(r["version"], r["bug"]): int(r["correct"]) for r in subset if r["condition"] == b}
    keys = sorted(set(A) & set(B))
    n10 = sum(1 for k in keys if A[k] == 1 and B[k] == 0); n01 = sum(1 for k in keys if A[k] == 0 and B[k] == 1)
    p = stats.binomtest(n10, n10 + n01, 0.5, alternative="greater").pvalue if n10 + n01 else 1.0
    # conditional (paired) odds ratio n10/n01 with exact Clopper-Pearson-based CI
    if n10 + n01:
        lo, hi = stats.binomtest(n10, n10 + n01).proportion_ci(0.95, method="exact")
        orl = lo / (1 - lo) if lo < 1 else math.inf; orh = hi / (1 - hi) if hi < 1 else math.inf
    else:
        orl = orh = float("nan")
    return dict(pairs=len(keys), a_correct=sum(A[k] for k in keys), b_correct=sum(B[k] for k in keys),
                discordant_a=n10, discordant_b=n01, paired_or=(n10 / n01) if n01 else math.inf,
                or_ci=[orl, orh], p_one_sided=p)

def glmm(a, b, subset, nq=20):
    rows = [r for r in subset if r["condition"] in (a, b)]
    reqs = sorted({r["requirement"] for r in rows}); apps = sorted({r["app"] for r in rows})
    ri = np.array([reqs.index(r["requirement"]) for r in rows]); y = np.array([int(r["correct"]) for r in rows])
    X = np.column_stack([np.ones(len(rows)), [1.0 if r["condition"] == a else 0.0 for r in rows]] +
                        [[1.0 if r["app"] == ap else 0.0 for r in rows] for ap in apps[1:]])
    gx, gw = special.roots_hermite(nq)
    def nll(th):
        beta, ls = th[:-1], th[-1]; s = math.exp(ls); eta = X @ beta; tot = 0.0
        for j in range(len(reqs)):
            m = ri == j; e = eta[m][:, None] + math.sqrt(2) * s * gx[None, :]
            ll = (y[m][:, None] * e - np.logaddexp(0, e)).sum(0)
            tot += special.logsumexp(ll, b=gw / math.sqrt(math.pi))
        return -tot
    th0 = np.zeros(X.shape[1] + 1); th0[-1] = -1
    res = optimize.minimize(nll, th0, method="BFGS")
    b1 = res.x[1]
    try:
        H = optimize.approx_fprime(res.x, lambda t: optimize.approx_fprime(t, nll, 1e-5), 1e-5)
        se = math.sqrt(np.linalg.inv((H + H.T) / 2)[1, 1])
    except Exception:
        se = float("nan")
    ok = res.success and abs(b1) < 10 and se == se and se < 10
    return dict(converged=bool(ok), log_or=b1, se=se, OR=math.exp(b1) if ok else None,
                ci=[math.exp(b1 - 1.96 * se), math.exp(b1 + 1.96 * se)] if ok else None,
                p_one_sided=float(1 - stats.norm.cdf(b1 / se)) if ok else None, requirements=len(reqs))

kept = [r for r in P if r["set"] == "kept" and r["correct"] != ""]
allv = [r for r in P if r["set"] in ("kept", "excluded") and r["correct"] != ""]
H = {"H1": ("GQ", "AA"), "H2": ("GQ", "S"), "H3": ("GQC", "GQ")}
for name, (a, b) in H.items():
    out[name] = {"contrast": f"{a} vs {b}", "mcnemar": mcnemar(a, b, kept), "glmm": glmm(a, b, kept),
                 "exploratory_all90": mcnemar(a, b, allv)}
# Holm over the tests actually used (GLMM if it converged, else McNemar)
ps = {k: (v["glmm"]["p_one_sided"] if v["glmm"]["converged"] else v["mcnemar"]["p_one_sided"]) for k, v in out.items()}
order = sorted(ps, key=ps.get); m = len(order); adj = {}; prev = 0
for i, k in enumerate(order):
    prev = max(prev, min(1, (m - i) * ps[k])); adj[k] = prev
for k in out: out[k]["p_used"] = ps[k]; out[k]["p_holm"] = adj[k]; out[k]["test_used"] = "glmm" if out[k]["glmm"]["converged"] else "mcnemar (registered fallback)"

def rate(rows, f):
    v = [int(r[f]) for r in rows if r[f] != ""]
    return (sum(v), len(v))
desc = {}
for c in ["S", "AA", "GQ", "GQC"]:
    k = [r for r in kept if r["condition"] == c]; o = [r for r in P if r["condition"] == c and r["set"] == "original"]
    a = [r for r in P if r["condition"] == c]
    desc[c] = {
        "kept_n": len(k), "kept_correct": rate(k, "correct"), "kept_ambiguity_recall": rate(k, "ambiguity_recall"),
        "kept_outcomes": collections.Counter(r["outcome"] for r in k),
        "kept_false_defect": rate(k, "false_defect"),
        "all90_by_type": {t: {"correct": rate([r for r in allv if r["condition"] == c and r["variant_type"] == t], "correct"),
                              "ambiguity_recall": rate([r for r in allv if r["condition"] == c and r["variant_type"] == t], "ambiguity_recall"),
                              "outcomes": collections.Counter(r["outcome"] for r in allv if r["condition"] == c and r["variant_type"] == t)}
                          for t in ["ambiguous", "incomplete", "inconsistent"]},
        "orig_recall": rate(o, "recall"),
        "orig_recall_fired": rate([r for r in o if r["bug_fired"] == "True"], "recall"),
        "orig_fp": rate(o, "false_positive"),
        "endings": collections.Counter(r["status"] for r in a),
        "median_minutes": float(np.median([float(r["minutes"]) for r in a])),
        "median_tokens_k": float(np.median([(float(r["tokens_in"] or 0) + float(r["tokens_out"] or 0)) / 1000 for r in a])),
        "median_actions": float(np.median([float(r["actions"] or 0) for r in a])),
        "median_calls": float(np.median([float(r["model_calls"] or 0) for r in a])),
        "items_for_human_per_run": float(np.mean([1 if r["outcome"] in ("defect", "question") else 0 for r in a])),
        "bug_fired": (sum(1 for r in a if r["bug"] == "on" and r["bug_fired"] == "True"), sum(1 for r in a if r["bug"] == "on")),
    }
# repeatability: Fleiss kappa of outcome over the three seeds
from itertools import groupby
reps = collections.defaultdict(dict)
for r in R:
    reps[(r["condition"], r["version"], r["bug"], r["requirement"])][r["repetition"]] = r["outcome"]
cats = ["defect", "question", "pass", "other"]
def fleiss(items):
    N = len(items); n = 3
    if not N: return None
    p = [sum(it.count(c) for it in items) / (N * n) for c in cats]
    Pi = [(sum(it.count(c) ** 2 for c in cats) - n) / (n * (n - 1)) for it in items]
    Pb, Pe = sum(Pi) / N, sum(x * x for x in p)
    return (Pb - Pe) / (1 - Pe) if Pe < 1 else 1.0, Pb
repeat = {}
for c in ["AA", "GQ", "GQC"]:
    items = [list(v.values()) for k, v in reps.items() if k[0] == c and len(v) == 3]
    repeat[c] = {"instances": len(items), "fleiss_kappa_and_agreement": fleiss(items)}
json.dump({"hypotheses": out, "descriptives": desc, "repeatability": repeat}, open(sys.argv[2], "w"), indent=1, default=str)
for k, v in out.items():
    print(k, v["contrast"], v["test_used"], "mcnemar", {x: v["mcnemar"][x] for x in ("a_correct", "b_correct", "discordant_a", "discordant_b", "p_one_sided")},
          "glmm", {x: v["glmm"][x] for x in ("converged", "OR", "ci", "p_one_sided")}, "holm", round(v["p_holm"], 4))
    print("   all90", {x: v["exploratory_all90"][x] for x in ("pairs", "a_correct", "b_correct", "discordant_a", "discordant_b", "p_one_sided")})
for c, d in desc.items(): print(c, json.dumps(d, default=str)[:900])
print(repeat)
