"""
build_review_sheet.py - turn the Colab `variants` output into variant_review.xlsx.

For every task and variant type it shows the three drafts reduced to the ONE step each
draft changes. The other steps always stay word for word from the original requirement
(the converter enforces this), so rewordings a draft made elsewhere are ignored.

    uv run --no-project --with openpyxl python build_review_sheet.py <gate-study folder> [tasks file]

tasks file: which tasks get rows (default: study/pilot_tasks.txt + study/selected_tasks.txt
if present, otherwise every task in the inputs file).
"""
from __future__ import annotations

import difflib
import json
import sys
from collections import defaultdict
from pathlib import Path

from openpyxl import Workbook
from openpyxl.comments import Comment
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.worksheet.datavalidation import DataValidation

TYPES = ["ambiguous", "incomplete", "inconsistent"]
FONT = "Arial"
INPUT_FILL = PatternFill("solid", start_color="FFF2CC")
HEAD_FILL = PatternFill("solid", start_color="1F3864")
THIN = Side(style="thin", color="BFBFBF")


def sim(a: str, b: str) -> float:
    return difflib.SequenceMatcher(None, a or "", b or "").ratio()


def changed_step(orig: list[dict], cand: list[dict]) -> dict:
    """Find the one step a draft meant to change: removed step, or largest change in an expected result."""
    if len(cand) < len(orig):  # a step was removed
        for i, s in enumerate(orig):
            if i >= len(cand) or sim(s["action"], cand[i]["action"]) < 0.6:
                return {"step": i + 1, "action": "", "expectation": "", "removed": True, "others": 0}
    norm = lambda s: " ".join((s or "").split()).strip(" .").lower()
    best, score = None, 2.0
    for i, (o, c) in enumerate(zip(orig, cand)):
        if norm(o["expectation"]) == norm(c.get("expectation", "")):
            continue  # unchanged expected result
        r = sim(o["expectation"], c.get("expectation", ""))
        if r < score:
            best, score = i, r
    if best is None:
        return {"step": None, "action": "", "expectation": "", "removed": False, "others": 0}
    others = sum(1 for i, (o, c) in enumerate(zip(orig, cand))
                 if i != best and (sim(o["action"], c.get("action", "")) < 0.9 or sim(o["expectation"], c.get("expectation", "")) < 0.9))
    return {"step": best + 1, "action": cand[best].get("action", ""), "expectation": cand[best].get("expectation", ""),
            "removed": False, "others": others}


def requirement_text(steps: list[dict]) -> str:
    return "\n".join(f"{i}. {s['action']}\n    Expected: {s['expectation']}" for i, s in enumerate(steps, 1))


def main() -> None:
    gs = Path(sys.argv[1])
    inputs = {json.loads(l)["id"]: json.loads(l) for l in (gs / "inputs" / "variants.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()}
    outs = sorted((gs / "outputs").glob("variants__*.jsonl"))
    if not outs:
        sys.exit("No outputs/variants__*.jsonl found")
    drafts = defaultdict(list)
    for line in outs[0].read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            if r.get("output"):
                drafts[r["id"]].append(r)
    if len(sys.argv) > 2:
        tasks = [t.strip().replace("/", "__") for t in Path(sys.argv[2]).read_text().split() if t.strip()]
    else:
        tasks = list(inputs)

    wb = Workbook()
    how = wb.active
    how.title = "How to use"
    review = wb.create_sheet("Review")
    cand_ws = wb.create_sheet("Candidates")
    orig_ws = wb.create_sheet("Original")

    # ---------------- Review sheet
    headers = ["Row ID", "Task", "Type", "Original requirement", "Draft 1", "Draft 2", "Draft 3",
               "Use", "Step to change", "New action", "New expected result", "Readings", "Notes", "Check"]
    widths = [8, 26, 12, 60, 44, 44, 44, 9, 9, 30, 44, 34, 24, 26]
    for c, (h, w) in enumerate(zip(headers, widths), 1):
        cell = review.cell(row=1, column=c, value=h)
        cell.font = Font(name=FONT, bold=True, color="FFFFFF")
        cell.fill = HEAD_FILL
        cell.alignment = Alignment(wrap_text=True, vertical="center")
        review.column_dimensions[cell.column_letter].width = w
    review.freeze_panes = "E2"
    use_dv = DataValidation(type="list", formula1='"1,2,3,own,drop"', allow_blank=True)
    use_dv.error, use_dv.errorTitle = "Choose 1, 2, 3, own or drop", "Use"
    review.add_data_validation(use_dv)
    step_dv = DataValidation(type="whole", operator="between", formula1="1", formula2="20", allow_blank=True)
    review.add_data_validation(step_dv)

    cand_ws.append(["key", "row_id", "draft", "step", "action", "expectation", "removed", "readings"])
    orig_ws.append(["task_id", "app", "task", "name", "steps_json"])

    row = 2
    for n, tid in enumerate(tasks):
        rec = inputs[tid]
        orig_ws.append([tid, rec["app"], tid.split("__", 1)[1], rec.get("name", ""), json.dumps(rec["steps"])])
        for t in TYPES:
            rid = f"{tid}__{t}"
            texts = []
            for k, d in enumerate(sorted(drafts.get(tid, []), key=lambda r: r["seed"])[:3], 1):
                v = d["output"].get(t) or {}
                info = changed_step(rec["steps"], v.get("steps", []))
                readings = " | ".join(v.get("readings", []))
                cand_ws.append([f"{rid}#{k}", rid, k, info["step"], info["action"], info["expectation"],
                                "yes" if info["removed"] else "no", readings])
                if info["step"] is None:
                    texts.append("(no change found: not usable)")
                    continue
                body = (f"Step {info['step']} removed" if info["removed"] else
                        f"Step {info['step']} expected result:\n{info['expectation'] or '(removed)'}")
                if readings:
                    body += f"\nReadings: {readings}"
                if info["others"]:
                    body += f"\n[model also reworded {info['others']} other step(s): ignored]"
                texts.append(body)
            while len(texts) < 3:
                texts.append("(draft not generated)")
            values = [rid, tid.replace("__", "/"), t, requirement_text(rec["steps"]) if t == "ambiguous" else "(see row above)",
                      *texts, None, None, None, None, None, None,
                      f'=IF(H{row}="","choose a draft",IF(H{row}="drop","dropped",IF(AND(H{row}="own",K{row}="",C{row}<>"incomplete"),"type the new expected result",IF(AND(H{row}="own",I{row}=""),"give the step to change","ok"))))']
            for c, v in enumerate(values, 1):
                cell = review.cell(row=row, column=c, value=v)
                cell.font = Font(name=FONT, size=10)
                cell.alignment = Alignment(wrap_text=True, vertical="top")
                cell.border = Border(bottom=THIN)
                if 8 <= c <= 13:
                    cell.fill = INPUT_FILL
            use_dv.add(f"H{row}")
            step_dv.add(f"I{row}")
            review.row_dimensions[row].height = 150 if t == "ambiguous" else 110
            row += 1
    review.auto_filter.ref = f"A1:N{row - 1}"

    # ---------------- How to use
    lines = [
        ("Variant review", True),
        ("For each task there are three rows: ambiguous, incomplete, inconsistent. Each draft column shows only the ONE step the draft changes. "
         "Every other step of the requirement stays word for word as in the original, whatever the draft did.", False),
        ("Fill in only the yellow columns on the Review sheet:", True),
        ("Use: 1, 2 or 3 takes that draft's changed step as it is. 'own' means you write the change yourself. 'drop' leaves this variant out.", False),
        ("Step to change, New expected result, Readings: leave empty to accept the chosen draft; type in them to override it. New action: leave empty to keep the original action. "
         "(any cell you fill wins over the draft). For an incomplete variant, an empty New expected result with 'own' removes that step's expected result.", False),
        ("Readings: the plausible interpretations, separated by ' | '. Needed later for the blind validation by the raters.", False),
        ("Check (grey column) tells you what is still missing. 'ok' means the row is complete.", False),
        ("What makes a good variant: realistic wording a product owner could write; exactly one step changed; for ambiguous at least two readings a tester "
         "could defend; for incomplete the step can no longer be checked; for inconsistent it contradicts ANOTHER step of the same requirement. Avoid 'X OR Y' phrasings: they read as two options, not as ambiguity. "
         "Many inconsistent drafts simply negate the original expected result ('does not match'): that is a different requirement, not an inconsistent one. Use 'own' and write a contradiction between two steps instead.", False),
        ("When done, save the file and run on your computer:", True),
        ("uv run --no-project --with openpyxl python review_to_variants.py variant_review.xlsx study\\variants_final.jsonl", False),
        ("Example of a completed row (illustration only):", True),
    ]
    how.column_dimensions["A"].width = 120
    r = 1
    for text, bold in lines:
        c = how.cell(row=r, column=1, value=text)
        c.font = Font(name=FONT, bold=bold, size=12 if r == 1 else 10)
        c.alignment = Alignment(wrap_text=True, vertical="top")
        r += 1
    example = [("Task", "indico/create_conference"), ("Type", "ambiguous"), ("Use", "own"), ("Step to change", 4),
               ("New action", "(empty: keep the original action)"),
               ("New expected result", "The conference appears in the list soon after it is saved"),
               ("Readings", "visible immediately after saving | visible after a page reload or a delay"),
               ("Notes", "Draft 2 used 'OR'; rewrote it")]
    for k, v in example:
        how.cell(row=r, column=1, value=f"{k}: {v}").font = Font(name=FONT, size=10, color="595959")
        r += 1

    for ws in (cand_ws, orig_ws):
        ws.sheet_state = "hidden"
        for rw in ws.iter_rows():
            for c in rw:
                c.font = Font(name=FONT, size=9)
    wb.active = 1
    out = Path("variant_review.xlsx")
    wb.save(out)
    print(f"Wrote {out} with {row - 2} rows for {len(tasks)} tasks")


if __name__ == "__main__":
    main()
