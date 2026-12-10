"""
review_to_variants.py - turn the reviewed variant_review.xlsx into study/variants_final.jsonl.

    uv run --no-project --with openpyxl python review_to_variants.py variant_review.xlsx study\\variants_final.jsonl

Rules (the same as on the 'How to use' sheet):
  Use = 1/2/3 : take that draft's changed step; any yellow cell you filled overrides it.
  Use = own   : your own change; 'Step to change' is required.
  Use = drop  : leave the variant out.   Empty: not reviewed yet (reported, left out).
Every step except the changed one is copied word for word from the original requirement.
Variant ids are random (fixed seed) so they do not reveal the type; the key is in the log file.
"""
from __future__ import annotations

import csv
import json
import random
import sys
from pathlib import Path

from openpyxl import load_workbook

SEED = 20261016


def text(v) -> str:
    return "" if v is None else str(v).strip()


def main() -> None:
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    wb = load_workbook(src, data_only=True)
    originals = {r[0]: {"app": r[1], "task": r[2], "steps": json.loads(r[4])}
                 for r in wb["Original"].iter_rows(min_row=2, values_only=True) if r[0]}
    drafts = {r[0]: {"step": r[3], "action": text(r[4]), "expectation": text(r[5]), "removed": r[6] == "yes",
                     "readings": text(r[7])}
              for r in wb["Candidates"].iter_rows(min_row=2, values_only=True) if r[0]}

    kept, problems, skipped = [], [], {"not reviewed": 0, "dropped": 0}
    for row in wb["Review"].iter_rows(min_row=2, values_only=True):
        rid, _, vtype = row[0], row[1], row[2]
        if not rid:
            continue
        use, step_in, action_in, exp_in, readings_in, notes = row[7], row[8], text(row[9]), text(row[10]), text(row[11]), text(row[12])
        use = text(use).lower()
        if use == "":
            skipped["not reviewed"] += 1
            continue
        if use == "drop":
            skipped["dropped"] += 1
            continue
        task_id = rid.rsplit("__", 1)[0]
        orig = originals[task_id]
        steps = [dict(s) for s in orig["steps"]]
        draft = None
        if use in ("1", "2", "3"):
            draft = drafts.get(f"{rid}#{use}")
            if not draft or draft["step"] is None:
                problems.append(f"{rid}: draft {use} has no usable change; choose another draft or 'own'")
                continue
        elif use != "own":
            problems.append(f"{rid}: Use must be 1, 2, 3, own or drop (found {use!r})")
            continue
        step = int(step_in) if step_in not in (None, "") else (int(draft["step"]) if draft else None)
        if not step or not 1 <= step <= len(steps):
            problems.append(f"{rid}: give a valid 'Step to change' (1-{len(steps)})")
            continue
        from_draft = draft is not None and int(draft["step"]) == step
        if from_draft and draft["removed"] and not (action_in or exp_in):
            steps.pop(step - 1)
        else:
            steps[step - 1]["action"] = action_in or steps[step - 1]["action"]  # drafts may reword actions: keep the original
            if exp_in or use == "own":
                steps[step - 1]["expectation"] = exp_in
            elif from_draft:
                steps[step - 1]["expectation"] = draft["expectation"]
        if steps == orig["steps"]:
            problems.append(f"{rid}: the result is identical to the original requirement")
            continue
        if vtype != "incomplete" and steps[min(step, len(steps)) - 1].get("expectation", "") == "":
            problems.append(f"{rid}: {vtype} variant has an empty expected result at step {step}")
            continue
        readings = [r.strip() for r in (readings_in or (draft["readings"] if from_draft else "")).split("|") if r.strip()]
        kept.append({"row_id": rid, "app": orig["app"], "task": orig["task"], "type": vtype, "changed_step": step,
                     "steps": steps, "readings": readings,
                     "source": f"draft {use}" + (" (edited)" if (action_in or exp_in or step_in) else "") if use != "own" else "own",
                     "notes": notes})

    rng = random.Random(SEED)
    ids = rng.sample(range(1000, 10000), len(kept))
    order = sorted(range(len(kept)), key=lambda i: kept[i]["row_id"])
    dst.parent.mkdir(parents=True, exist_ok=True)
    with dst.open("w", encoding="utf-8") as f:
        for n, i in enumerate(order):
            v = kept[i]
            v["variant_id"] = f"V{ids[n]}"
            f.write(json.dumps({k: v[k] for k in ("variant_id", "app", "task", "type", "changed_step", "steps", "readings")}) + "\n")
    log = dst.with_name("variant_review_log.csv")
    with log.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["variant_id", "row_id", "type", "changed_step", "source", "readings", "notes"])
        for i in order:
            v = kept[i]
            w.writerow([v["variant_id"], v["row_id"], v["type"], v["changed_step"], v["source"], " | ".join(v["readings"]), v["notes"]])

    print(f"Kept {len(kept)} variants -> {dst}")
    print(f"Log with the id-to-type key -> {log}")
    print(f"Not reviewed yet: {skipped['not reviewed']}, dropped: {skipped['dropped']}")
    if problems:
        print(f"\n{len(problems)} row(s) need attention (left out):")
        for p in problems:
            print("  - " + p)


if __name__ == "__main__":
    main()
