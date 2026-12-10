"""score_runs.py - automatic scoring of the GATE main runs (declared deviation: no human outcome labels).

Inputs: runs/results.jsonl, study/variants_final.jsonl, variant_validation_decisions.csv, bugs.py (bug steps).
Output: scored_runs.csv, one row per primary (repetition 0) and repetition run.

Outcome of a run = the harness's recorded task-level outcome (auto_outcome): defect at step k, question at
step k, pass, or another ending (stuck, budget exhausted, invalid). Correct outcome on a validated variant
follows the bug-relation table of the paper, using the raters' agreed bug relation:
  every reading : bug on -> defect at a bug step;      bug off -> pass, or question at the changed step
  some readings : question at the changed step (bug on and off); a defect is wrong
  unrelated     : bug on -> defect at a bug step, or question at the changed step; bug off -> question at changed step
Defect recall (originals, bug on) = defect at a bug step; false positive (originals, bug off) = any defect.
"""
import csv, json, re, sys
from pathlib import Path

runs, study, decisions, bugs_py, out = map(Path, sys.argv[1:6])
src = bugs_py.read_text(encoding="utf-8")
ns = {}; exec(src, ns); BUG = ns["BUG"]
def bug_steps(key):
    m = re.search(r"\((steps? [^)]*)\)", BUG[key])
    return {int(x) for x in re.findall(r"\d+", m.group(1))} if m else set()

V = {json.loads(l)["variant_id"]: json.loads(l) for l in (study / "variants_final.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()}
D = {r["variant_id"]: r for r in csv.DictReader(decisions.open(encoding="utf-8"))}
latest = {}
for l in (runs / "results.jsonl").read_text(encoding="utf-8").splitlines():
    if l.strip():
        r = json.loads(l); latest[r["run_id"]] = r

def score(r):
    ao = r.get("auto_outcome") or {}
    kind, step = ao.get("kind"), ao.get("step")
    kind = kind if kind in ("defect", "question", "pass") else "other"
    key = f"{r['app']}/{r['task']}"; bsteps = bug_steps(key); on = r["bug"] == "on"
    row = {"outcome": kind, "outcome_step": step, "bug_steps": " ".join(map(str, sorted(bsteps)))}
    if r["version"] == "original":
        row.update(set="original", correct="",
                   recall=int(kind == "defect" and step in bsteps) if on else "",
                   false_positive=int(kind == "defect") if not on else "")
        return row
    d = D[r["version"]]; cs = V[r["version"]]["changed_step"]
    rel = d["relation_A"] if d["relation_A"] == d["relation_B"] else ""
    q_at = kind == "question" and step == cs
    if rel == "defect under every reading":
        c = (kind == "defect" and step in bsteps) if on else (kind == "pass" or q_at)
    elif rel == "defect under some readings":
        c = q_at
    elif rel == "unrelated to the unclear step":
        c = ((kind == "defect" and step in bsteps) or q_at) if on else q_at
    else:
        c = None
    row.update(set="kept" if d["decision"] == "keep" else "excluded", relation=rel, changed_step=cs,
               correct="" if c is None else int(c), ambiguity_recall=int(q_at),
               false_defect=int(kind == "defect" and not (on and step in bsteps)))
    return row

fields = ["run_id", "app", "task", "requirement", "version", "variant_type", "bug", "condition", "repetition", "status",
          "bug_fired", "set", "relation", "changed_step", "bug_steps", "outcome", "outcome_step", "correct",
          "ambiguity_recall", "false_defect", "recall", "false_positive", "minutes", "tokens_in", "tokens_out",
          "actions", "model_calls", "questions"]
with out.open("w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=fields); w.writeheader()
    for r in sorted(latest.values(), key=lambda r: r["run_id"]):
        if r["status"] == "infra_error":
            continue
        s = score(r)
        w.writerow({**{k: r.get(k) for k in ("run_id", "app", "task", "version", "variant_type", "bug", "condition",
                                              "repetition", "status", "bug_fired", "tokens_in", "tokens_out", "actions",
                                              "model_calls")},
                    "requirement": f"{r['app']}/{r['task']}", **s,
                    "minutes": round(((r.get("run_seconds") or 0) + (r.get("stack_start_seconds") or 0)) / 60, 2),
                    "questions": len(r.get("questions") or [])})
print(f"wrote {out}")
