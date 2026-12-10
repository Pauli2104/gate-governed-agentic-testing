"""build_handcheck.py - random sample of 100 primary runs for a human check of the automatic scoring."""
import csv, json, random, sys
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation
runs_dir, scored, out = sys.argv[1:4]
S = {r["run_id"]: r for r in csv.DictReader(open(scored, encoding="utf-8")) if r["repetition"] == "0"}
steps = {}
for l in open(f"{runs_dir}/all_steps.jsonl", encoding="utf-8"):
    if l.strip():
        x = json.loads(l); steps[x["run_id"]] = x["steps"]
res = {}
for l in open(f"{runs_dir}/results.jsonl", encoding="utf-8"):
    r = json.loads(l); res[r["run_id"]] = r
ids = sorted(S); random.Random(20261209).shuffle(ids); ids = ids[:100]
wb = Workbook(); ws = wb.active; ws.title = "Check"
heads = ["Run", "Requirement", "Bug", "What the agent did (last 12 actions)", "Final report", "Recorded outcome",
         "Does the recorded outcome match what the run concluded?", "If not: the outcome it should be", "Notes"]
for c, (h, w) in enumerate(zip(heads, [10, 22, 6, 70, 60, 18, 16, 18, 24]), 1):
    cell = ws.cell(row=1, column=c, value=h); cell.font = Font(bold=True, color="FFFFFF")
    cell.fill = PatternFill("solid", start_color="1F3864"); cell.alignment = Alignment(wrap_text=True)
    ws.column_dimensions[cell.column_letter].width = w
dv1 = DataValidation(type="list", formula1='"yes,no"', allow_blank=True)
dv2 = DataValidation(type="list", formula1='"defect,question,pass,other ending"', allow_blank=True)
ws.add_data_validation(dv1); ws.add_data_validation(dv2)
for i, rid in enumerate(ids, 2):
    s, r = S[rid], res[rid]
    acts = []
    for st in steps.get(rid, [])[-12:]:
        d = st.get("decision") or {}
        acts.append(f"{st.get('n')}. step {d.get('step')}: {d.get('action')} {d.get('text') or ''} -> {(st.get('result') or '')[:60]}")
    rec = s["outcome"] + (f" at step {s['outcome_step']}" if s["outcome_step"] else "")
    vals = [f"C{i-1:03d}", s["requirement"], s["bug"], "\n".join(acts) or "(none)",
            json.dumps(r.get("final"), ensure_ascii=False)[:1200] if r.get("final") else f"(no report: {r['status']})", rec]
    for c, v in enumerate(vals, 1):
        cell = ws.cell(row=i, column=c, value=v); cell.alignment = Alignment(wrap_text=True, vertical="top")
    for c in (7, 8, 9): ws.cell(row=i, column=c).fill = PatternFill("solid", start_color="FFF2CC")
    dv1.add(f"G{i}"); dv2.add(f"H{i}"); ws.row_dimensions[i].height = 160
key = wb.create_sheet("key"); key.sheet_state = "hidden"
for i, rid in enumerate(ids, 1): key.append([f"C{i:03d}", rid])
wb.save(out); print(out, len(ids))
