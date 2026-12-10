"""
quickcheck.py - end-to-end check of the laptop setup for the GATE study.

What it does, for ONE benchmark task:
  1. starts the task's own Docker Compose stack (app + database + browser),
     using the WebTestPilot benchmark's runner (seeding, login, bug injection);
  2. attaches to the stack's browser and takes the page's accessibility snapshot;
  3. asks the local Ollama model for the first action (JSON-schema output);
  4. prints timings, so you can plan how long the main runs will take;
  5. removes the stack again.
Nothing is clicked: this checks the plumbing, it does not run the experiment.

Put this file in the ROOT of your WebTestPilot clone (next to `baselines/` and
`benchmark/`), make sure Docker Desktop and Ollama are running, then:

    uv run --no-project --with playwright==1.60.0 --with pyyaml --with ollama \
        python quickcheck.py --list
    uv run --no-project --with playwright==1.60.0 --with pyyaml --with ollama \
        python quickcheck.py bookstack <task> --model qwen3:8b
    ... add --bug to start the stack with the task's injected bug.

The first run of each app builds its Docker images and can take 5-15 minutes.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent
BENCHMARK = ROOT / "benchmark"
APPS = ["bookstack", "indico", "invoiceninja", "prestashop"]
SNAPSHOT_CHAR_CAP = 10_000  # about 2,500 tokens, the cap used in the study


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
    be.TaskEnvironment._gate_lf_patch = True

ACTION_SCHEMA = {
    "type": "object",
    "properties": {
        "action": {
            "type": "string",
            "enum": ["click", "type", "select", "navigate", "scroll", "question", "finish"],
        },
        "target": {
            "type": "string",
            "description": "Role and accessible name of the element, copied from the snapshot",
        },
        "text": {"type": "string", "description": "Text to type or option to select, if any"},
        "reason": {"type": "string"},
    },
    "required": ["action", "target", "reason"],
}

SYSTEM_PROMPT = (
    "You are a software tester. You operate a web page only through its accessibility "
    "snapshot. Given the current test step and the snapshot, reply with exactly one next "
    "action as JSON. Use 'question' if the step's expected result is unclear."
)


def list_tasks() -> None:
    for app in APPS:
        cases = sorted((BENCHMARK / app / "test_cases").glob("*.yaml"))
        bugs = {p.stem for p in (BENCHMARK / app / "bugs").glob("*.js")}
        print(f"\n{app} ({len(cases)} tasks)")
        for case in cases:
            steps = len(yaml.safe_load(case.read_text(encoding="utf-8")).get("steps", []))
            flag = "bug" if case.stem in bugs else "   "
            print(f"  {case.stem:<50} {steps:>2} steps  {flag}")


def load_task(app: str, task: str) -> dict:
    path = BENCHMARK / app / "test_cases" / f"{task}.yaml"
    if not path.exists():
        sys.exit(f"Task not found: {path}\nRun with --list to see the task names.")
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def ask_model(host: str, model: str, step: dict, snapshot: str) -> dict:
    import ollama

    client = ollama.Client(host=host)
    user = (
        f"Test step: {step.get('action', '')}\n"
        f"Expected result: {step.get('expectation', '')}\n\n"
        f"Page snapshot:\n{snapshot}"
    )
    started = time.perf_counter()
    response = chat_call(
        client,
        model=model,
        messages=[{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}],
        format=ACTION_SCHEMA,
        options={"temperature": 0, "seed": 42, "num_ctx": 8192},
    )
    seconds = time.perf_counter() - started

    def rate(count_key: str, dur_key: str) -> float | None:
        count, dur = response[count_key], response[dur_key]
        return round(count / (dur / 1e9), 1) if count and dur else None

    try:
        action = json.loads(response["message"]["content"])
    except json.JSONDecodeError:
        action = {"unparsed": response["message"]["content"]}
    return {
        "seconds": round(seconds, 1),
        "prompt_tokens": response["prompt_eval_count"],
        "output_tokens": response["eval_count"],
        "prompt_tokens_per_s": rate("prompt_eval_count", "prompt_eval_duration"),
        "output_tokens_per_s": rate("eval_count", "eval_duration"),
        "action": action,
        "think": think_option(client, model),
    }


def model_digest(host: str, model: str) -> str | None:
    import ollama

    for entry in ollama.Client(host=host).list()["models"]:
        if entry["model"] == model or entry["model"] == f"{model}:latest":
            return entry["digest"]
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("app", nargs="?", choices=APPS)
    parser.add_argument("task", nargs="?", help="task file name without .yaml (see --list)")
    parser.add_argument("--list", action="store_true", help="list the benchmark tasks and exit")
    parser.add_argument("--bug", action="store_true", help="start the stack with the task's injected bug")
    parser.add_argument("--model", default="qwen3:8b", help="Ollama model tag (default: qwen3:8b)")
    parser.add_argument("--host", default="http://127.0.0.1:11434", help="Ollama address")
    parser.add_argument("--no-model", action="store_true", help="skip the model call")
    ensure_utf8_mode()
    args = parser.parse_args()

    if not BENCHMARK.is_dir():
        sys.exit("benchmark/ not found. Put this file in the WebTestPilot repository root and run "
                 "`git submodule update --init benchmark`.")
    if args.list:
        list_tasks()
        return
    if not (args.app and args.task):
        parser.error("give an app and a task, or use --list")

    # Imported here so --list works without the runner's dependencies.
    from playwright.sync_api import sync_playwright
    from baselines.const import ApplicationEnum
    from baselines.environment import TaskEnvironment, connect_to_environment
    patch_task_dirs()

    task = load_task(args.app, args.task)
    bug_path = BENCHMARK / args.app / "bugs" / f"{args.task}.js"
    if args.bug and not bug_path.exists():
        sys.exit(f"--bug given but {bug_path} does not exist")

    logs = ROOT / "quickcheck_logs"
    logs.mkdir(exist_ok=True)
    model_tag = "nomodel" if args.no_model else args.model.replace(":", "-").replace("/", "-")
    label = f"{args.app}_{args.task}_{'bug' if args.bug else 'nobug'}_{model_tag}"
    env = TaskEnvironment(
        ApplicationEnum(args.app),
        task.get("setup_function", ""),
        bug_path if args.bug else None,
        logs / f"{label}_environment.log",
    )

    report: dict = {"app": args.app, "task": args.task, "bug": args.bug, "steps": len(task["steps"])}
    print(f"Starting the {args.app} stack for '{args.task}' (bug {'on' if args.bug else 'off'})...")
    started = time.perf_counter()
    try:
        cdp_url = env.start()
        report["stack_start_seconds"] = round(time.perf_counter() - started, 1)
        print(f"Stack ready in {report['stack_start_seconds']} s")

        with sync_playwright() as playwright:
            browser, _, page = connect_to_environment(playwright, cdp_url)
            from gate import snapshot as gate_snapshot  # the exact page view the agent gets in the study
            snapshot = gate_snapshot(page)
            report["start_url"] = page.url
            report["snapshot_chars"] = len(snapshot)
            report["snapshot_tokens_approx"] = len(snapshot) // 4
            try:  # set by the benchmark's browser after login; needed for bug injection
                report["bug_script_active"] = page.evaluate(
                    "() => sessionStorage.getItem('__flash_ui_active__') !== null"
                )
            except Exception:
                report["bug_script_active"] = None
            trimmed = snapshot[:SNAPSHOT_CHAR_CAP]
            print("\n--- First 40 lines of the snapshot the agent will read ---")
            print("\n".join(trimmed.splitlines()[:40]))
            print("---")

            if not args.no_model:
                print(f"\nAsking {args.model} for the first action (CPU: this can take a minute)...")
                report["model"] = args.model
                try:
                    report["model_digest"] = model_digest(args.host, args.model)
                    report["first_call"] = ask_model(args.host, args.model, task["steps"][0], trimmed)
                except Exception as e:
                    report["model_error"] = f"{type(e).__name__}: {e}"[:1500]
                    print("Model call failed:", report["model_error"][:500])
            browser.close()
    except Exception as e:
        report["error"] = f"{type(e).__name__}: {e}"[:3000]
        print("Failed:", report["error"][:800])
    finally:
        env.stop()

    if "first_call" in report:
        per_step = report["first_call"]["seconds"] + 3  # plus about 3 s to act and re-snapshot
        steps = min(report["steps"] * 2, 20)              # agents take about 2 actions per step, capped at 20
        report["estimate_minutes_per_run"] = round((per_step * steps + report["stack_start_seconds"]) / 60, 1)

    out = logs / f"{label}_report.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\n" + json.dumps(report, indent=2))
    print(f"\nSaved to {out}")
    if "estimate_minutes_per_run" in report:
        print(f"Rough estimate: {report['estimate_minutes_per_run']} minutes per agent run "
              f"(stack start included). Use the pilot for the real figure.")


if __name__ == "__main__":
    main()
