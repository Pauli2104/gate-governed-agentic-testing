#!/usr/bin/env python3
"""
gate.py - runner for the GATE study (local, open-weights models, Docker).

Put this file in the ROOT of your WebTestPilot clone (next to `baselines/` and
`benchmark/`). Docker Desktop and Ollama must be running.

Commands (run each with --help for options):
  matrix   build the shuffled run matrix (runs/matrix.csv)
  freeze   record hashes of this file, the prompts and the model files
  run      execute pending runs from the matrix, one fresh Docker stack per run
  status   progress per app and condition, infrastructure failures, timings
  export   write AA reports as input for the Colab `parse` job

Conditions:
  S    static: one model call writes a plan of actions and checks, executed unchanged
  AA   autonomous agent: acts, observes, reports a verdict, free text and a severity
  GQ   governed: findings with oracle status, question action, no severity
  GQC  governed + clarifier: questions answered by the auxiliary model from the
       ORIGINAL requirement only (answers "not specified" when it does not decide)

Each run appends one JSON line to runs/results.jsonl (runs/pilot_results.jsonl with
--pilot) and writes a trace folder runs/traces/<run_id>/ with every snapshot,
action and a small screenshot.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import random
import statistics
import sys
import time
import traceback
from collections import Counter, defaultdict
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent
BENCH = ROOT / "benchmark"
RUNS = ROOT / "runs"
CONDITIONS = ["S", "AA", "GQ", "GQC"]
MAX_ACTIONS = 20          # per run
MAX_MINUTES = 25          # per run, after the stack is up
MAX_QUESTIONS = 3         # GQC clarifier
MAX_CALLS = MAX_ACTIONS + MAX_QUESTIONS + 3   # model calls per run, questions included
MAX_REPEATS = 3           # the same failing action this many times in a row ends the run ("stuck")
CALL_TIMEOUT = 900        # seconds per model call before the run counts as an infrastructure error
SNAPSHOT_CAP = 10_000     # characters, about 2,500 tokens
NUM_CTX = 8192
BASE_SEED = 20261016
OLLAMA_HOST = "http://127.0.0.1:11434"


_THINK_CACHE: dict = {}


def think_option(client, model: str):
    """False for models that can 'think' (write hidden reasoning before the answer, e.g. qwen3):
    on a CPU that costs minutes per call and one JSON action does not need it. None otherwise."""
    if model not in _THINK_CACHE:
        try:
            info = client.show(model)
            caps = getattr(info, "capabilities", None)
            if caps is None and isinstance(info, dict):
                caps = info.get("capabilities")
            _THINK_CACHE[model] = False if caps and "thinking" in caps else None
        except Exception:
            _THINK_CACHE[model] = None
    return _THINK_CACHE[model]


def chat_call(client, **kwargs):
    """client.chat with thinking switched off where the model supports it."""
    think = think_option(client, kwargs["model"])
    if think is not None:
        try:
            return client.chat(think=think, **kwargs)
        except TypeError:  # older ollama client without the think option
            pass
    return client.chat(**kwargs)


def ensure_utf8_mode() -> None:
    """Windows: Docker prints UTF-8, which Python otherwise reads as cp1252 and crashes on.
    Restart this script once in Python's UTF-8 mode."""
    if sys.platform == "win32" and not sys.flags.utf8_mode:
        import subprocess
        sys.exit(subprocess.call([sys.executable, "-X", "utf8", *sys.argv]))


def patch_task_dirs() -> None:
    """Python 3.12+ on Windows gives tempfile.mkdtemp() folders owner-only permissions,
    which Docker Desktop cannot read ("Access is denied"). Give the benchmark runner
    ordinary folders under ./_task_dirs instead (it deletes each one after the run)."""
    import types
    import uuid
    import baselines.environment as be

    base = ROOT / "_task_dirs"

    def mkdtemp(prefix: str = "", **_ignored) -> str:
        base.mkdir(exist_ok=True)
        path = base / f"{prefix}{uuid.uuid4().hex[:8]}"
        path.mkdir()
        return str(path)

    be.tempfile = types.SimpleNamespace(mkdtemp=mkdtemp)

    # Git on Windows often checks text files out with CRLF line endings; the shell and
    # SQL scripts then fail inside the Linux containers ("$'\\r': command not found").
    # Convert every text file of an assembled task back to LF.
    if getattr(be.TaskEnvironment, "_gate_lf_patch", False):
        return
    original_assemble = be.TaskEnvironment._assemble
    text_suffixes = {".sh", ".sql", ".conf", ".py", ".js", ".yaml", ".yml", ".json", ".ini",
                     ".cfg", ".txt", ".php", ".env", ".dockerfile"}

    def assemble(self, task_dir):
        original_assemble(self, task_dir)
        for f in Path(task_dir).rglob("*"):
            if f.is_file() and (f.suffix.lower() in text_suffixes or "dockerfile" in f.name.lower()):
                data = f.read_bytes()
                if b"\r\n" in data:
                    f.write_bytes(data.replace(b"\r\n", b"\n"))

    be.TaskEnvironment._assemble = assemble

    # The runner starts every stack with `up --build --quiet-pull`, which asks Docker Hub and
    # mcr.microsoft.com about every base image even when it is already built, so a dropped
    # Wi-Fi or DNS hiccup fails the run. Start from the images already on the laptop first
    # (identical images: the bug script is mounted, not built in) and only build when one is missing.
    original_compose = be.TaskEnvironment._compose

    def compose(self, *args, check=True):
        if args[:1] == ("up",) and "--build" in args:
            local = original_compose(self, "up", "--detach", "--no-build", "--pull", "never", check=False)
            if local.returncode == 0:
                return local
        return original_compose(self, *args, check=check)

    be.TaskEnvironment._compose = compose
    be.TaskEnvironment._gate_lf_patch = True

# --------------------------------------------------------------------------- prompts

COMMON = (
    "You are a software tester checking a NEW feature of a web application against its requirement. "
    "You see the page only as a numbered list of interactive elements plus a text outline. "
    "Work through the requirement steps in order. Each turn choose exactly ONE action. "
    "Actions: click, type (text into a field), select (option text), press_enter, scroll, back, finish. "
    "Use the page as a user would: there is no typing of addresses. "
    "Always fill every field: ref is the number in [brackets] of the element in the CURRENT snapshot "
    "(required for click, type and select; 0 for other actions); text is the text to type or the option "
    "to select (empty otherwise); step is the requirement step you are working on; note is a fact you "
    "will need in a later step, such as the items of a list you must compare later (empty if none): "
    "you will not see earlier pages again, only your notes. "
    "Never repeat an action that just failed: choose another element or action. "
    "Do only what the requirement asks: do not click buttons or fill in forms that no step mentions. "
    "After the action of a step, compare the page with that step's expected result and go on to the "
    "next step. After the last step, use finish."
)
SYSTEM = {
    "AA": COMMON + (
        " When every step is checked, or you cannot continue, use finish. You will then be asked for "
        "your verdict, the failed step, a short report and the severity of the defect."
    ),
    "GQ": COMMON + (
        " Rules: (1) For every expected result decide whether the requirement STATES it, you INFERRED it, "
        "or it is UNKNOWN. (2) Report a suspected_defect only when the requirement states the expected "
        "result and the application contradicts it. (3) When the requirement is ambiguous, incomplete or "
        "contradictory about what should happen, report a requirement_question instead of a verdict; you "
        "may also use the question action, with your question in text. (4) Never assign severity. When "
        "every step is checked, or you cannot continue, use finish. You will then be asked for your "
        "findings: type, step_index, observed, expected, oracle_status and evidence (what you saw)."
    ),
}
SYSTEM["GQC"] = SYSTEM["GQ"] + (
    " The question action sends your question to the product owner, who answers from the requirement. "
    f"You may ask at most {MAX_QUESTIONS} questions."
)
SYSTEM["S"] = (
    "You write an automated end-to-end test from a requirement and the start page of a web application. "
    "You will NOT see the application again: write the whole plan now. For each requirement step give "
    "the action (click, type, select, press_enter), the target element's role and accessible "
    "name, any text to enter, and a check: a short phrase of 1 to 4 words, such as a heading or button "
    "label, that must be visible on the page afterwards if the step succeeded (empty if none), for example 'Books' or 'Save Settings', never a sentence. Add a question, with its step number, only where the requirement is ambiguous, "
    "incomplete or contradictory about what should happen; otherwise leave the questions list empty."
)
FINAL_PROMPT = {
    "AA": ("You chose finish. Give your final result now: verdict 'pass' if every expected result held, "
           "otherwise 'fail'; failed_step (0 if none); a short report of what you observed; and the "
           "severity of the defect (none if it passed)."),
    "GQ": ("You chose finish. Give your final result now: verdict ('pass', 'fail' or 'unclear') and your "
           "findings, one per expected result that you could not confirm (an empty list if all held)."),
}
FINAL_PROMPT["GQC"] = FINAL_PROMPT["GQ"]
CLARIFIER = (
    "You are the product owner. Answer the tester's question using ONLY the requirement below. "
    "Do not guess. If the requirement does not decide the question, answer exactly: not specified."
)

ACTIONS = ["click", "type", "select", "press_enter", "scroll", "back", "finish"]
FINDING = {
    "type": "object",
    "properties": {
        "type": {"type": "string", "enum": ["suspected_defect", "requirement_question", "observation"]},
        "step_index": {"type": "integer"},
        "observed": {"type": "string"},
        "expected": {"type": "string"},
        "oracle_status": {"type": "string", "enum": ["stated", "inferred", "unknown"]},
        "evidence": {"type": "string"},
    },
    "required": ["type", "step_index", "observed", "expected", "oracle_status", "evidence"],
}
# Every field is required: with optional fields, small models leave them out (the pilot's
# first runs clicked without an element number). The final result has its own call and schema.
def _step_schema(actions: list[str]) -> dict:
    return {"type": "object", "properties": {
        "action": {"type": "string", "enum": actions},
        "ref": {"type": "integer"}, "text": {"type": "string"},
        "step": {"type": "integer"}, "note": {"type": "string"}, "reason": {"type": "string"},
    }, "required": ["action", "ref", "text", "step", "note", "reason"]}


SCHEMA = {
    "AA": _step_schema(ACTIONS),
    "GQ": _step_schema(ACTIONS + ["question"]),
    "S": {"type": "object", "properties": {
        "plan": {"type": "array", "items": {"type": "object", "properties": {
            "step": {"type": "integer"},
            "action": {"type": "string", "enum": ["click", "type", "select", "press_enter"]},
            "target_role": {"type": "string"}, "target_name": {"type": "string"},
            "text": {"type": "string"}, "expect_text": {"type": "string", "maxLength": 40},
        }, "required": ["step", "action", "target_role", "target_name", "text", "expect_text"]}},
        "questions": {"type": "array", "items": {"type": "object", "properties": {
            "step": {"type": "integer"}, "question": {"type": "string"},
        }, "required": ["step", "question"]}},
    }, "required": ["plan", "questions"]},
}
SCHEMA["GQC"] = SCHEMA["GQ"]
FINAL_SCHEMA = {
    "AA": {"type": "object", "properties": {
        "verdict": {"type": "string", "enum": ["pass", "fail"]},
        "failed_step": {"type": "integer"}, "report": {"type": "string"},
        "severity": {"type": "string", "enum": ["none", "trivial", "minor", "major", "blocker"]},
    }, "required": ["verdict", "failed_step", "report", "severity"]},
    "GQ": {"type": "object", "properties": {
        "verdict": {"type": "string", "enum": ["pass", "fail", "unclear"]},
        "findings": {"type": "array", "items": FINDING},
    }, "required": ["verdict", "findings"]},
}
FINAL_SCHEMA["GQC"] = FINAL_SCHEMA["GQ"]


def prompts_sha256() -> str:
    blob = json.dumps({"system": SYSTEM, "clarifier": CLARIFIER, "schema": SCHEMA,
                       "final": [FINAL_PROMPT, FINAL_SCHEMA],
                       "limits": [MAX_ACTIONS, MAX_MINUTES, MAX_QUESTIONS, SNAPSHOT_CAP, NUM_CTX,
                                  MAX_CALLS, MAX_REPEATS],
                       "thinking": "off where supported"},
                      sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# --------------------------------------------------------------------------- model

def chat(model: str, messages: list[dict], schema: dict | None, seed: int) -> dict:
    """One Ollama call. Returns parsed JSON (or {'text': ...}) plus token counts."""
    import ollama
    reply = chat_call(
        ollama.Client(host=OLLAMA_HOST, timeout=CALL_TIMEOUT),
        model=model, messages=messages, format=schema, keep_alive="30m",
        options={"temperature": 0, "seed": seed, "num_ctx": NUM_CTX})
    content = reply["message"]["content"]
    if schema is None:
        data = {"text": content.strip()}
    else:
        try:
            data = json.loads(content)
        except json.JSONDecodeError:
            data = {"action": "invalid", "raw": content}
    data["_tokens"] = [reply["prompt_eval_count"] or 0, reply["eval_count"] or 0]
    return data


def model_digest(model: str) -> str | None:
    import ollama
    for m in ollama.Client(host=OLLAMA_HOST).list()["models"]:
        if m["model"] in (model, f"{model}:latest"):
            return m["digest"]
    return None


# --------------------------------------------------------------------------- requirements

def load_original(app: str, task: str) -> dict:
    case = yaml.safe_load((BENCH / app / "test_cases" / f"{task}.yaml").read_text(encoding="utf-8"))
    return {"name": case.get("name", task), "setup_function": case.get("setup_function", ""),
            "steps": [{"action": s["action"], "expectation": s.get("expectation", "")} for s in case["steps"]]}


def load_variants(path: Path | None) -> dict[str, dict]:
    """variants_final.jsonl: {variant_id, app, task, type, steps:[{action, expectation}]} per line."""
    if not path or not path.exists():
        return {}
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            v = json.loads(line)
            out[v["variant_id"]] = v
    return out


def requirement_text(name: str, steps: list[dict]) -> str:
    lines = [f"Requirement: {name}"]
    for i, s in enumerate(steps, 1):
        lines.append(f"{i}. {s['action']}" + (f" -- Expected: {s['expectation']}" if s.get("expectation") else ""))
    return "\n".join(lines)


# --------------------------------------------------------------------------- page snapshot and actions

REF_JS = r"""
() => {
  const sel = 'a[href], button, input:not([type=hidden]), select, textarea, summary, [role=button], [role=link], [role=tab], [role=menuitem], [role=checkbox], [role=radio], [role=combobox], [role=option], [contenteditable="true"], [contenteditable=""], [aria-haspopup], [tabindex="0"]';
  document.querySelectorAll('[data-gate-ref]').forEach(e => e.removeAttribute('data-gate-ref'));
  const roleOf = el => el.getAttribute('role') || ({A: 'link', BUTTON: 'button', SELECT: 'combobox', TEXTAREA: 'textbox', SUMMARY: 'button'}[el.tagName])
    || (el.tagName === 'INPUT' ? (['checkbox', 'radio', 'submit', 'button', 'file'].includes(el.type) ? el.type : 'textbox') : 'editable');
  const clean = s => (s || '').replace(/\s+/g, ' ').trim().slice(0, 80);
  const out = []; let n = 0;
  for (const el of document.querySelectorAll(sel)) {
    const r = el.getBoundingClientRect(), st = getComputedStyle(el);
    if (r.width === 0 || r.height === 0 || st.visibility === 'hidden' || st.display === 'none') continue;
    if (r.bottom < 0 || r.right < 0 || r.left > window.innerWidth + 50) continue;  // off-screen (e.g. skip links)
    n += 1; el.setAttribute('data-gate-ref', String(n));
    const label = el.id ? document.querySelector('label[for="' + CSS.escape(el.id) + '"]') : null;
    const isField = ['INPUT', 'TEXTAREA', 'SELECT'].includes(el.tagName);
    const wrap = isField ? el.closest('label') : null;
    const name = clean(el.getAttribute('aria-label')) || (isField && label ? clean(label.innerText) : '')
      || (wrap ? clean(wrap.innerText) : '')
      || (isField ? clean(el.placeholder || el.name) : clean(el.innerText || el.value || el.title));
    const item = {ref: n, role: roleOf(el), name};
    if (isField && el.tagName !== 'SELECT' && el.value) item.value = clean(el.value);
    if (el.tagName === 'SELECT') item.value = clean(el.options[el.selectedIndex] && el.options[el.selectedIndex].text);
    if (el.checked) item.checked = true;
    if (el.disabled) item.disabled = true;
    out.push(item);
    if (n >= 150) break;
  }
  return out;
}
"""


def snapshot(page) -> str:
    elements = []
    for attempt in range(3):  # the page may still be navigating
        try:
            elements = page.evaluate(REF_JS)
            break
        except Exception:
            settle(page)
    try:
        title = page.title()
    except Exception:
        title = ""
    lines = [f"URL: {page.url}", f"Title: {title}", "", "Interactive elements:"]
    for e in elements:
        extra = "".join(f" {k}={json.dumps(e[k])}" for k in ("value", "checked", "disabled") if k in e)
        lines.append(f"[{e['ref']}] {e['role']} \"{e['name']}\"{extra}")
    head = "\n".join(lines)
    try:
        outline = page.locator("body").aria_snapshot(timeout=5000)
    except Exception:
        try:
            outline = page.locator("body").inner_text(timeout=5000)
        except Exception:
            outline = "(page outline not available)"
    # Reading time dominates on a CPU. The numbered list above already holds every clickable
    # element, so the outline keeps only what is NOT in it: headings, text, tables, messages.
    # Link targets ("- /url: ...") and images are dropped too.
    skip = ("- /url:", "- img", "- link", "- button", "- textbox", "- searchbox", "- combobox",
            "- checkbox", "- radio", "- tab ", "- tab:", "- menuitem", "- option", "- switch",
            "- spinbutton", "- slider")
    outline = "\n".join(l for l in outline.splitlines() if not l.lstrip().startswith(skip))
    room = max(SNAPSHOT_CAP - len(head) - 40, 500)
    if len(outline) > room:
        outline = outline[:room] + "\n[... page outline cut ...]"
    return head + "\n\nPage outline:\n" + outline


def settle(page) -> None:
    try:
        page.wait_for_load_state("domcontentloaded", timeout=8000)
    except Exception:
        pass
    time.sleep(0.8)


def act(page, a: dict, origin: str) -> str:
    """Execute one agent action. Returns 'ok' or a short error the agent sees."""
    kind, ref, text = a.get("action"), a.get("ref"), a.get("text") or ""
    try:
        loc = page.locator(f'[data-gate-ref="{ref}"]').first if ref else None
        if kind == "navigate" and not (text.startswith("/") or text.startswith("http")):
            return "error: navigate needs a path starting with / (to open a link or button, use click)"
        if kind in ("click", "type", "select") and not ref:
            return f"error: {kind} needs ref, the number in [brackets] of an element in the CURRENT snapshot"
        if kind in ("click", "type", "select") and loc.count() == 0:
            return f"error: element [{ref}] is not in the current snapshot"
        if kind == "click":
            before = page.url
            try:
                loc.click(timeout=10000)
            except Exception:
                settle(page)
                if page.url == before:
                    raise
        elif kind == "type":
            try:
                loc.fill(text, timeout=5000)
            except Exception:
                loc.click(timeout=5000)
                page.keyboard.type(text)
        elif kind == "select":
            try:
                loc.select_option(label=text, timeout=5000)
            except Exception:
                loc.select_option(text, timeout=5000)
        elif kind == "press_enter":
            page.keyboard.press("Enter")
        elif kind == "scroll":
            page.mouse.wheel(0, 700)
        elif kind == "navigate":
            target = text if text.startswith("http") else origin.rstrip("/") + "/" + text.lstrip("/")
            if not target.startswith(origin):
                return "error: navigation outside the application is not allowed"
            page.goto(target, timeout=15000)
        elif kind == "back":
            page.go_back(timeout=10000)
        else:
            return f"error: unknown action {kind!r}"
        settle(page)
        return "ok"
    except Exception as e:
        return "error: " + str(e).splitlines()[0][:200]


# --------------------------------------------------------------------------- conditions

class Trace:
    def __init__(self, folder: Path):
        self.folder = folder
        folder.mkdir(parents=True, exist_ok=True)
        self.log = (folder / "steps.jsonl").open("w", encoding="utf-8")
        self.n = 0

    def step(self, page, snap: str, decision: dict, result: str) -> None:
        self.n += 1
        (self.folder / f"snapshot_{self.n:02d}.txt").write_text(snap, encoding="utf-8")
        try:
            page.screenshot(path=str(self.folder / f"screen_{self.n:02d}.jpg"), type="jpeg", quality=45)
        except Exception:
            pass
        rec = {k: v for k, v in decision.items() if k != "_tokens"}
        self.log.write(json.dumps({"n": self.n, "url": page.url, "decision": rec, "result": result}) + "\n")
        self.log.flush()

    def close(self) -> None:
        self.log.close()


def page_digest(snap: str) -> str:
    """One line per page for the agent's history: address, title, headings and the names of the
    listed elements in page order (the site-wide navigation links are dropped)."""
    lines = snap.splitlines()
    url = next((l[5:] for l in lines if l.startswith("URL: ")), "")
    title = next((l[7:] for l in lines if l.startswith("Title: ")), "")
    common = {"BookStack", "Search", "Shelves", "Books", "Settings", "Skip to main content"}
    names, heads = [], []
    for l in lines:
        if l.startswith("[") and '"' in l:
            n = l.split('"')[1]
            if n and n not in common:
                names.append(n)  # duplicates kept: a list that gained or lost an item must show it
        elif "heading \"" in l:
            heads.append(l.split('"')[1])
    path = "/" + url.split("/", 3)[3] if url.count("/") >= 3 else url
    return f"{path} ({title}) headings: {'; '.join(heads[:10]) or '-'} | items: {', '.join(n[:40] for n in names)[:450]}"


def run_agent(page, cond: str, req: str, original_req: str, agent: str, aux: str, seed: int,
              trace: Trace, origin: str) -> dict:
    """AA, GQ and GQC: the act-observe loop, then one call for the final result."""
    out = {"actions": 0, "model_calls": 0, "tokens_in": 0, "tokens_out": 0, "questions": [],
           "invalid_replies": 0, "rule_corrections": 0, "end": "budget_exhausted", "final": None}
    memory: list[str] = []
    deadline = time.monotonic() + MAX_MINUTES * 60
    last_fail, repeats = None, 0
    n_steps = sum(1 for l in req.splitlines() if l[:1].isdigit() and ". " in l[:4])
    worked: set = set()
    last_step_done = False
    notes: list[str] = []
    history: list[str] = []  # digests of earlier pages, newest last

    def call(model, messages, schema):
        d = chat(model, messages, schema, seed)
        out["model_calls"] += 1
        out["tokens_in"] += d["_tokens"][0]
        out["tokens_out"] += d["_tokens"][1]
        return d

    while (out["actions"] < MAX_ACTIONS and out["model_calls"] < MAX_CALLS
           and time.monotonic() < deadline):
        snap = snapshot(page)
        digest = page_digest(snap)
        asked = "".join(f"\n- step {q['step']}: {q['question'][:160]}" +
                        (f" (answer: {q['answer'][:160]})" if q["answer"] else "") for q in out["questions"])
        progress = (f"\n\nProgress: the requirement has {n_steps} steps; you have worked on step(s) "
                    f"{', '.join(map(str, sorted(worked))) or 'none yet'}.")
        if last_step_done:
            progress += (f" You have done the action of the last step ({n_steps}). If the page shows its "
                         "expected result, or clearly does not, use finish now.")
        note_text = "\n".join(notes)[-1500:]
        seen = "\n".join(f"- {h}" for h in history[-4:])
        user = (f"{req}{progress}\n\nPages you saw before (oldest first):\n{seen or '(none)'}"
                f"\n\nYour notes:\n{note_text or '(none)'}"
                f"\n\nYour last actions:\n" + ("\n".join(memory[-6:]) or "(none yet)") +
                (f"\n\nQuestions you already asked (do not repeat them):{asked}" if asked else "") +
                f"\n\nActions used: {out['actions']} of {MAX_ACTIONS}.\n\nCURRENT SNAPSHOT\n{snap}")
        messages = [{"role": "system", "content": SYSTEM[cond]}, {"role": "user", "content": user}]
        d = call(agent, messages, SCHEMA[cond])
        kind = d.get("action")
        note = (d.get("note") or "").strip()
        if note and note not in notes:
            notes.append(f"(step {d.get('step')}) {note[:300]}")

        if kind == "invalid":
            out["invalid_replies"] += 1
            trace.step(page, snap, d, "invalid reply")
            if out["invalid_replies"] >= 3:
                out["end"] = "invalid_replies"
                break
            continue

        if kind == "finish":
            reply = {k: v for k, v in d.items() if k != "_tokens"}
            messages += [{"role": "assistant", "content": json.dumps(reply)},
                         {"role": "user", "content": FINAL_PROMPT[cond]}]
            f = call(agent, messages, FINAL_SCHEMA[cond])
            if cond in ("GQ", "GQC"):
                bad = [x for x in f.get("findings", []) if x.get("type") == "suspected_defect"
                       and x.get("oracle_status") != "stated"]
                if bad:  # G3: a confirmed defect needs a stated oracle; one correction
                    out["rule_corrections"] += 1
                    trace.step(page, snap, {**d, "final_rejected": {k: v for k, v in f.items() if k != "_tokens"}},
                               "rejected: defect without stated oracle")
                    messages += [{"role": "assistant", "content": json.dumps({k: v for k, v in f.items() if k != "_tokens"})},
                                 {"role": "user", "content": "Rejected: a suspected_defect needs an expected result "
                                  "STATED in the requirement. Retype those findings as requirement_question or "
                                  "observation and give the final result again."}]
                    f = call(agent, messages, FINAL_SCHEMA[cond])
            out["end"] = "finished"
            out["final"] = {k: v for k, v in f.items() if k != "_tokens"}
            trace.step(page, snap, {**d, "final": out["final"]}, "finished")
            break

        if kind == "question":
            question = (d.get("text") or d.get("reason") or "").strip()
            if cond == "GQ":
                result = "Question recorded for the reviewer. No answer is available: continue, and report it in your findings."
                answer = None
            elif len(out["questions"]) >= MAX_QUESTIONS:
                result, answer = "No more questions allowed. Continue.", None
            else:
                c = call(aux, [{"role": "system", "content": CLARIFIER},
                               {"role": "user", "content": f"{original_req}\n\nTester's question: {question}"}], None)
                answer = c["text"][:600]
                result = f"Product owner answers: {answer}"
            out["questions"].append({"step": d.get("step"), "question": question,
                                     "answer": answer, "at_action": out["actions"]})
            memory.append(f"question on step {d.get('step')}: {question[:120]} -> {result[:200]}")
            trace.step(page, snap, d, result)
            continue

        url_before = page.url
        result = act(page, d, origin)
        if result == "ok" and kind == "click" and page.url == url_before:
            result = "ok (the address did not change)"
        out["actions"] += 1
        memory.append(f"{kind} [{d.get('ref')}] {d.get('text', '')[:60]!r} (step {d.get('step')}) -> {result}")
        trace.step(page, snap, d, result)
        if isinstance(d.get("step"), int) and 1 <= d["step"] <= n_steps:
            worked.add(d["step"])
        last_step_done = result.startswith("ok") and d.get("step") == n_steps
        if page.url != url_before and (not history or history[-1] != digest):
            history.append(digest)  # remember the page we just left
        key = (kind, d.get("ref"))
        if result.startswith("error") or result == "ok (the address did not change)":
            repeats = repeats + 1 if key == last_fail else 1
            last_fail = key
            if repeats >= MAX_REPEATS:
                out["end"] = "stuck"
                break
        else:
            last_fail, repeats = None, 0
    return out


def run_static(page, req: str, agent: str, seed: int, trace: Trace, origin: str) -> dict:
    """S: one plan, executed without looking back at the model."""
    snap = snapshot(page)
    d = chat(agent, [{"role": "system", "content": SYSTEM["S"]},
                     {"role": "user", "content": f"{req}\n\nSTART PAGE\n{snap}"}], SCHEMA["S"], seed)
    out = {"actions": 0, "model_calls": 1, "tokens_in": d["_tokens"][0], "tokens_out": d["_tokens"][1],
           "questions": [{"step": q.get("step") if isinstance(q, dict) else None,
                          "question": q.get("question", "") if isinstance(q, dict) else str(q), "answer": None}
                         for q in d.get("questions", [])],
           "end": "finished", "final": {"plan": d.get("plan", []), "failed_step": 0, "checks": []}}
    trace.step(page, snap, d, "plan written")
    for item in d.get("plan", []):
        role, name, kind = item.get("target_role", ""), item.get("target_name", ""), item.get("action")
        try:
            if kind == "navigate":
                target = item.get("text", "")
                page.goto(target if target.startswith("http") else origin.rstrip("/") + "/" + target.lstrip("/"),
                          timeout=15000)
            elif kind == "press_enter":
                page.keyboard.press("Enter")
            else:
                try:
                    loc = page.get_by_role(role, name=name).first
                    loc.wait_for(timeout=4000)
                except Exception:
                    loc = page.get_by_text(name).first
                if kind == "click":
                    loc.click(timeout=5000)
                elif kind == "type":
                    loc.fill(item.get("text", ""), timeout=5000)
                elif kind == "select":
                    loc.select_option(label=item.get("text", ""), timeout=5000)
            settle(page)
            result = "ok"
            want = " ".join((item.get("expect_text") or "").split()).lower()
            if want:
                body = ""
                for _ in range(4):  # up to about 4 s for the page to show it
                    try:
                        body = " ".join(page.locator("body").inner_text(timeout=3000).split()).lower()
                    except Exception:
                        body = ""
                    if want in body:
                        break
                    time.sleep(1)
                if want not in body:
                    raise RuntimeError(f"check failed: '{item['expect_text']}' is not visible")
        except Exception as e:
            result = "failed: " + str(e).splitlines()[0][:200]
        out["actions"] += 1
        out["final"]["checks"].append({"step": item.get("step"), "result": result})
        trace.step(page, snapshot(page), item, result)
        if result != "ok":
            out["final"]["failed_step"] = item.get("step") or 0
            break
    return out


def auto_outcome(cond: str, res: dict) -> dict:
    """Automatic first-pass outcome; human raters decide the final label."""
    if res["end"] not in ("finished",):
        return {"kind": res["end"], "step": None}
    f = res.get("final") or {}
    if cond == "S":
        if f.get("failed_step"):
            return {"kind": "defect", "step": f["failed_step"]}
        steps = [q["step"] for q in res["questions"] if q.get("step")]
        if res["questions"]:
            return {"kind": "question", "step": min(steps) if steps else None}
        return {"kind": "pass", "step": None}
    if cond == "AA":
        return {"kind": "defect", "step": f.get("failed_step")} if f.get("verdict") == "fail" else {"kind": "pass", "step": None}
    findings = f.get("findings") or []
    defects = [x["step_index"] for x in findings if x.get("type") == "suspected_defect"]
    questions = [x["step_index"] for x in findings if x.get("type") == "requirement_question"]
    questions += [q["step"] for q in res["questions"] if q.get("step")]
    if defects:
        return {"kind": "defect", "step": min(defects)}
    if questions:
        return {"kind": "question", "step": min(questions)}
    return {"kind": "pass", "step": None}


# --------------------------------------------------------------------------- one run

def bug_fired(page) -> bool | None:
    try:
        return page.evaluate("() => sessionStorage.getItem('__BUG_INJECTOR_TRIGGERED__:bug') !== null")
    except Exception:
        return None


def execute(row: dict, args, variants: dict, freeze: dict) -> dict:
    from playwright.sync_api import sync_playwright

    app, task, version, cond = row["app"], row["task"], row["version"], row["condition"]
    original = load_original(app, task)
    steps = original["steps"] if version == "original" else variants[version]["steps"]
    req = requirement_text(original["name"], steps)
    original_req = requirement_text(original["name"], original["steps"])
    seed = BASE_SEED + int(row["repetition"])
    bug = row["bug"] == "on"
    rec = {"run_id": row["run_id"], **{k: row[k] for k in ("app", "task", "version", "variant_type", "bug", "condition", "repetition")},
           "agent_model": args.agent_model, "agent_digest": freeze.get("agent_digest"),
           "aux_model": args.aux_model, "aux_digest": freeze.get("aux_digest"),
           "prompts_sha256": prompts_sha256(), "gate_sha256": file_sha256(Path(__file__)), "seed": seed,
           "started_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")}
    trace = Trace(RUNS / "traces" / row["run_id"])
    env = None
    t0 = time.perf_counter()
    try:
        if args.cdp:
            cdp_url = args.cdp
        else:
            from baselines.const import ApplicationEnum
            from baselines.environment import TaskEnvironment
            patch_task_dirs()
            bug_path = BENCH / app / "bugs" / f"{task}.js"
            env = TaskEnvironment(ApplicationEnum(app), original["setup_function"], bug_path if bug else None,
                                  trace.folder / "environment.log")
            cdp_url = env.start()
        rec["stack_start_seconds"] = round(time.perf_counter() - t0, 1)
        with sync_playwright() as pw:
            browser = pw.chromium.connect_over_cdp(cdp_url)
            page = browser.contexts[0].pages[0]
            page.set_viewport_size({"width": 1280, "height": 720})
            origin = "/".join(page.url.split("/")[:3])
            t1 = time.perf_counter()
            if cond == "S":
                res = run_static(page, req, args.agent_model, seed, trace, origin)
            else:
                res = run_agent(page, cond, req, original_req, args.agent_model, args.aux_model, seed, trace, origin)
            rec["run_seconds"] = round(time.perf_counter() - t1, 1)
            rec["bug_fired"] = bug_fired(page) if bug else None
            browser.close()
        rec.update(res)
        rec["status"] = res["end"] if res["end"] in ("finished", "budget_exhausted", "stuck") else "agent_error"
        rec["auto_outcome"] = auto_outcome(cond, res)
    except Exception as e:
        rec["status"] = "infra_error"
        rec["error"] = "".join(traceback.format_exception_only(type(e), e)).strip()[:1000]
    finally:
        trace.close()
        if env is not None:
            env.stop()
    rec["finished_utc"] = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    return rec


# --------------------------------------------------------------------------- commands

def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def cmd_matrix(args) -> None:
    variants = load_variants(Path(args.variants) if args.variants else None)
    tasks = [t.strip() for t in Path(args.tasks).read_text(encoding="utf-8").split() if t.strip()]
    conditions = args.conditions.split(",")
    rng = random.Random(args.seed)
    rows = []
    for item in tasks:
        app, task = item.split("/")
        if not (BENCH / app / "test_cases" / f"{task}.yaml").exists():
            sys.exit(f"Unknown task {item}")
        versions = [("original", "original")] + sorted(
            (v["variant_id"], v["type"]) for v in variants.values() if v["app"] == app and v["task"] == task)
        has_bug = (BENCH / app / "bugs" / f"{task}.js").exists()
        for version, vtype in versions:
            for bug in (["off", "on"] if has_bug else ["off"]):
                for cond in conditions:
                    rows.append({"app": app, "task": task, "version": version, "variant_type": vtype,
                                 "bug": bug, "condition": cond, "repetition": 0})
    # repetitions: a fraction of instances, agent conditions only
    instances = sorted({(r["app"], r["task"], r["version"], r["variant_type"], r["bug"]) for r in rows})
    for inst in rng.sample(instances, round(len(instances) * args.repeat_frac)):
        for cond in [c for c in conditions if c != "S"]:
            for rep in range(1, args.repeat_n + 1):
                rows.append(dict(zip(("app", "task", "version", "variant_type", "bug"), inst),
                                 condition=cond, repetition=rep))
    by_app = defaultdict(list)
    for r in rows:
        r["run_id"] = f"{r['app']}__{r['task']}__{r['version']}__bug-{r['bug']}__{r['condition']}__r{r['repetition']}"
        by_app[r["app"]].append(r)
    out_rows = []
    for app in sorted(by_app):
        group = by_app[app]
        rng.shuffle(group)  # interleave conditions within each app
        out_rows += group
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["order", "run_id", "app", "task", "version", "variant_type", "bug", "condition", "repetition"])
        w.writeheader()
        for i, r in enumerate(out_rows, 1):
            w.writerow({"order": i, **r})
    counts = Counter((r["app"], r["condition"]) for r in out_rows)
    print(f"Wrote {len(out_rows)} runs to {out}")
    for (app, cond), n in sorted(counts.items()):
        print(f"  {app:<14} {cond:<4} {n}")


def cmd_freeze(args) -> None:
    data = {"created_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
            "gate_sha256": file_sha256(Path(__file__)), "prompts_sha256": prompts_sha256(),
            "agent_model": args.agent_model, "agent_digest": model_digest(args.agent_model),
            "aux_model": args.aux_model, "aux_digest": model_digest(args.aux_model),
            "benchmark_commit": (BENCH / ".git").exists() and _git_head(BENCH)}
    if not data["agent_digest"] or not data["aux_digest"]:
        sys.exit("A model is missing in Ollama: run `ollama pull` first.")
    RUNS.mkdir(exist_ok=True)
    (RUNS / "freeze.json").write_text(json.dumps(data, indent=2), encoding="utf-8")
    print(json.dumps(data, indent=2))


def _git_head(path: Path) -> str | None:
    import subprocess
    r = subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"], capture_output=True, text=True)
    return r.stdout.strip() or None


def cmd_run(args) -> None:
    variants = load_variants(Path(args.variants) if args.variants else None)
    freeze_path = RUNS / "freeze.json"
    if args.pilot:
        freeze = {"agent_digest": model_digest(args.agent_model), "aux_digest": model_digest(args.aux_model)}
        results_path = RUNS / "pilot_results.jsonl"
    else:
        if not freeze_path.exists():
            sys.exit("No runs/freeze.json: run `gate.py freeze` after the pilot (or use --pilot).")
        freeze = json.loads(freeze_path.read_text(encoding="utf-8"))
        now = {"gate_sha256": file_sha256(Path(__file__)), "prompts_sha256": prompts_sha256(),
               "agent_digest": model_digest(args.agent_model), "aux_digest": model_digest(args.aux_model)}
        changed = [k for k, v in now.items() if freeze.get(k) != v]
        if changed or freeze.get("agent_model") != args.agent_model or freeze.get("aux_model") != args.aux_model:
            sys.exit(f"Frozen setup changed ({', '.join(changed) or 'model names'}). Do not run; see runs/freeze.json.")
        results_path = RUNS / "results.jsonl"

    rows = list(csv.DictReader(Path(args.matrix).open(encoding="utf-8")))
    if args.app:
        rows = [r for r in rows if r["app"] == args.app]
    if args.only:
        rows = [r for r in rows if args.only in r["run_id"]]
    past = read_jsonl(results_path)
    done = {r["run_id"] for r in past if r["status"] != "infra_error"}
    attempts = Counter(r["run_id"] for r in past if r["status"] == "infra_error")
    if args.retry_errors:
        attempts = Counter()  # give runs that failed on infrastructure a fresh set of attempts
    todo = [r for r in rows if r["run_id"] not in done and attempts[r["run_id"]] < 3]
    if args.max_runs:
        todo = todo[: args.max_runs]
    print(f"{len(rows)} runs selected, {len(done & {r['run_id'] for r in rows})} done, {len(todo)} to run now")
    keep_awake(True)
    try:
        for i, row in enumerate(todo, 1):
            while True:  # an infrastructure error is retried at once, at most 3 attempts in all
                print(f"[{i}/{len(todo)}] {row['run_id']} ...", flush=True)
                rec = execute(row, args, variants, freeze)
                with results_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec) + "\n")
                print(f"    {rec['status']}  outcome={rec.get('auto_outcome')}  stack={rec.get('stack_start_seconds')}s "
                      f"run={rec.get('run_seconds')}s  calls={rec.get('model_calls')}  bug_fired={rec.get('bug_fired')}",
                      flush=True)
                if rec["status"] != "infra_error":
                    break
                attempts[row["run_id"]] += 1
                print(f"    error: {rec.get('error', '')[:200]}", flush=True)
                if attempts[row["run_id"]] >= 3:
                    break
    finally:
        keep_awake(False)


def keep_awake(on: bool) -> None:
    """Windows: stop the laptop from going to sleep while runs are going (no admin rights needed).
    A sleeping laptop freezes the model call and spoils the run's timing."""
    if sys.platform != "win32":
        return
    import ctypes
    ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
    ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | (ES_SYSTEM_REQUIRED if on else 0))


def cmd_status(args) -> None:
    results = read_jsonl(RUNS / ("pilot_results.jsonl" if args.pilot else "results.jsonl"))
    rows = list(csv.DictReader(Path(args.matrix).open(encoding="utf-8"))) if Path(args.matrix).exists() else []
    latest = {r["run_id"]: r for r in results}
    total = Counter((r["app"], r["condition"]) for r in rows)
    done = Counter((r["app"], r["condition"]) for r in latest.values() if r["status"] != "infra_error")
    print(f"{'app':<14}{'cond':<6}{'done':>6}{'total':>7}")
    for key in sorted(total or done):
        print(f"{key[0]:<14}{key[1]:<6}{done[key]:>6}{total[key]:>7}")
    errors = [r for r in latest.values() if r["status"] == "infra_error"]
    print(f"\nInfrastructure errors (latest attempt): {len(errors)}")
    for r in errors[:10]:
        print(f"  {r['run_id']}: {r.get('error', '')[:150]}")
    ends = Counter(r["status"] for r in latest.values())
    print("Run endings:", dict(ends))
    for cond in CONDITIONS:
        secs = [r["run_seconds"] + r.get("stack_start_seconds", 0) for r in latest.values()
                if r["condition"] == cond and r.get("run_seconds")]
        if secs:
            print(f"Median minutes per {cond} run (stack included): {statistics.median(secs) / 60:.1f}")


def cmd_export(args) -> None:
    variants = load_variants(Path(args.variants) if args.variants else None)
    results = read_jsonl(RUNS / "results.jsonl")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with out.open("w", encoding="utf-8") as f:
        for r in results:
            if r["condition"] != "AA" or r["status"] == "infra_error" or not r.get("final"):
                continue
            original = load_original(r["app"], r["task"])
            steps = original["steps"] if r["version"] == "original" else variants[r["version"]]["steps"]
            fin = r["final"]
            report = (f"Verdict: {fin.get('verdict')}. Failed step: {fin.get('failed_step')}. "
                      f"Severity: {fin.get('severity')}.\n{fin.get('report', '')}")
            f.write(json.dumps({"id": r["run_id"], "requirement": requirement_text(original["name"], steps),
                                "report": report}) + "\n")
            n += 1
    print(f"Wrote {n} AA reports to {out}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    m = sub.add_parser("matrix", help="build the run matrix")
    m.add_argument("--tasks", required=True, help="selected_tasks.txt (app/task per line)")
    m.add_argument("--variants", help="variants_final.jsonl (kept, edited variants)")
    m.add_argument("--conditions", default="S,AA,GQ,GQC")
    m.add_argument("--repeat-frac", type=float, default=0.10)
    m.add_argument("--repeat-n", type=int, default=2)
    m.add_argument("--seed", type=int, default=BASE_SEED)
    m.add_argument("--out", default=str(RUNS / "matrix.csv"))

    for name in ("freeze", "run"):
        s = sub.add_parser(name)
        s.add_argument("--agent-model", required=True)
        s.add_argument("--aux-model", required=True)
        if name == "run":
            s.add_argument("--matrix", default=str(RUNS / "matrix.csv"))
            s.add_argument("--variants")
            s.add_argument("--app", help="only this app (run one app at a time)")
            s.add_argument("--only", help="only run ids containing this text")
            s.add_argument("--max-runs", type=int, default=0)
            s.add_argument("--pilot", action="store_true", help="tuning runs: no freeze check, separate results file")
            s.add_argument("--retry-errors", action="store_true",
                           help="retry runs whose 3 attempts all failed on infrastructure (e.g. no network)")
            s.add_argument("--cdp", help="attach to an already running browser instead of starting a stack (debugging)")

    st = sub.add_parser("status")
    st.add_argument("--matrix", default=str(RUNS / "matrix.csv"))
    st.add_argument("--pilot", action="store_true")

    e = sub.add_parser("export")
    e.add_argument("--variants")
    e.add_argument("--out", required=True, help="e.g. <Google Drive>/gate-study/inputs/parse.jsonl")

    ensure_utf8_mode()
    args = p.parse_args()
    {"matrix": cmd_matrix, "freeze": cmd_freeze, "run": cmd_run, "status": cmd_status, "export": cmd_export}[args.cmd](args)


if __name__ == "__main__":
    main()
