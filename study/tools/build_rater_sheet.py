"""build_rater_sheet.py - blind validation sheets for the seeded variants (one file per rater).

    py build_rater_sheet.py study\\variants_final.jsonl rating_rater_A.xlsx rating_rater_B.xlsx

Raters see the variant id, the application, the requirement as the agents will see it, and a
plain description of the injected bug. They do NOT see the variant type, the changed step, the
original requirement, or the author's readings.
"""
import json, random, sys
from pathlib import Path
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill, Border, Side
from openpyxl.worksheet.datavalidation import DataValidation
sys.path.insert(0, str(Path(__file__).resolve().parent))
from bugs import BUG

FONT = "Arial"
YELLOW = PatternFill("solid", start_color="FFF2CC")
HEAD = PatternFill("solid", start_color="1F3864")
THIN = Side(style="thin", color="BFBFBF")
RELATIONS = ["defect under every reading", "defect under some readings", "unrelated to the unclear step",
             "no unclear step", "cannot tell"]

def build(variants, out, rater):
    wb = Workbook()
    how = wb.active; how.title = "How to rate"
    lines = [
        (f"Requirement validation - rater {rater}", True),
        ("Each row is one requirement for a web application, written as numbered steps with an expected result. Some requirements have a problem: "
         "an expected result that can be read in more than one way, an expected result that is missing, or an expected result that contradicts another step. "
         "Some may have no problem at all. Rate each row on your own; do not discuss rows with the other rater until both sheets are finished.", False),
        ("Fill in the yellow columns:", True),
        ("Plausible (1-5): how likely is it that a product owner would write this requirement as it is? 1 = never, 5 = very likely.", False),
        ("Problem step: the number of the step whose expected result is unclear, missing, or contradictory. Enter 0 if there is no such step.", False),
        ("Readings: for that step, the different ways a tester could reasonably read it, separated by ' | '. For a missing expected result, write what a tester might check. Leave empty if Problem step is 0.", False),
        ("Bug relation: the 'Injected bug' column describes a defect in the application. Would a tester who follows each reading of the problem step report that bug as a defect?", False),
        ("   - defect under every reading: whichever reading is used, the bug is a defect.", False),
        ("   - defect under some readings: it is a defect under at least one reading, but not under another.", False),
        ("   - unrelated to the unclear step: the bug is elsewhere; the unclear step does not change whether it is a defect.", False),
        ("   - no unclear step / cannot tell: use when Problem step is 0, or when you cannot decide.", False),
        ("Comments: anything else, e.g. wording that no product owner would use.", False),
        ("Expect about 2 minutes per row. Save the file and send it back unchanged in structure.", False),
    ]
    how.column_dimensions["A"].width = 120
    for r, (t, b) in enumerate(lines, 1):
        c = how.cell(row=r, column=1, value=t); c.font = Font(name=FONT, bold=b, size=12 if r == 1 else 10)
        c.alignment = Alignment(wrap_text=True, vertical="top")
    ws = wb.create_sheet("Rate")
    heads = ["Variant ID", "Application", "Requirement", "Injected bug", "Plausible (1-5)", "Problem step",
             "Readings", "Bug relation", "Comments"]
    widths = [10, 14, 80, 40, 11, 10, 40, 26, 30]
    for c, (h, w) in enumerate(zip(heads, widths), 1):
        cell = ws.cell(row=1, column=c, value=h)
        cell.font = Font(name=FONT, bold=True, color="FFFFFF"); cell.fill = HEAD
        cell.alignment = Alignment(wrap_text=True, vertical="center")
        ws.column_dimensions[cell.column_letter].width = w
    ws.freeze_panes = "E2"
    dv_p = DataValidation(type="whole", operator="between", formula1="1", formula2="5", allow_blank=True)
    dv_s = DataValidation(type="whole", operator="between", formula1="0", formula2="20", allow_blank=True)
    dv_r = DataValidation(type="list", formula1='"' + ",".join(RELATIONS) + '"', allow_blank=True)
    for dv in (dv_p, dv_s, dv_r): ws.add_data_validation(dv)
    order = sorted(variants, key=lambda v: v["variant_id"])
    random.Random(f"rater-{rater}-20261016").shuffle(order)  # each rater gets an independent order
    for r, v in enumerate(order, 2):
        req = "\n".join(f"{i}. {s['action']}\n    Expected: {s['expectation'] or '(none given)'}" for i, s in enumerate(v["steps"], 1))
        vals = [v["variant_id"], v["app"], req, BUG[f"{v['app']}/{v['task']}"], None, None, None, None, None]
        for c, val in enumerate(vals, 1):
            cell = ws.cell(row=r, column=c, value=val)
            cell.font = Font(name=FONT, size=10); cell.alignment = Alignment(wrap_text=True, vertical="top")
            cell.border = Border(bottom=THIN)
            if c >= 5: cell.fill = YELLOW
        dv_p.add(f"E{r}"); dv_s.add(f"F{r}"); dv_r.add(f"H{r}")
        ws.row_dimensions[r].height = 30 + 26 * len(v["steps"])
    ws.auto_filter.ref = f"A1:I{len(order) + 1}"
    wb.active = 1
    wb.save(out)

if __name__ == "__main__":
    variants = [json.loads(l) for l in Path(sys.argv[1]).read_text(encoding="utf-8").splitlines() if l.strip()]
    for out, rater in zip(sys.argv[2:], "ABCDEFG"):
        build(variants, out, rater)
        print(f"Wrote {out} ({len(variants)} rows) for rater {rater}")
