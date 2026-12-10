"""parse_aa.py - turn the autonomous agent's (AA) free-text reports into the Gate finding format.

Preregistered step: AA's reports are parsed by the auxiliary model (Mistral 7B Instruct v0.3) so that
raters see AA findings in the same neutral form as the governed agents' findings. 10% are later
checked by hand. Resumable: runs already in the output file are skipped.

    cd C:\\gate\\WebTestPilot
    py parse_aa.py

Needs: runs\\results.jsonl, runs\\originals.json, study\\variants_final.jsonl, and the Ollama model
mistral:7b-instruct-v0.3-q4_K_M. Output: runs\\aa_parsed.jsonl
"""
from __future__ import annotations
import json, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODEL = "mistral:7b-instruct-v0.3-q4_K_M"
HOST = "http://127.0.0.1:11434"
SEED = 20261016
OUT = ROOT / "runs" / "aa_parsed.jsonl"

SCHEMA = {"type": "object", "properties": {"findings": {"type": "array", "items": {"type": "object", "properties": {
    "type": {"type": "string", "enum": ["suspected_defect", "requirement_question", "observation"]},
    "step_index": {"type": "integer"},
    "observed": {"type": "string"}, "expected": {"type": "string"}, "evidence": {"type": "string"},
}, "required": ["type", "step_index", "observed", "expected", "evidence"]}}}, "required": ["findings"]}

SYSTEM = ("You convert a software tester's report into structured findings. Use only information that is in "
          "the report; never add, infer or improve anything. One finding per distinct issue the report describes. "
          "type: 'suspected_defect' if the report says the application behaved wrongly; 'requirement_question' "
          "if it says the requirement is unclear, missing or contradictory; 'observation' for anything else. "
          "step_index: the requirement step it concerns (0 if the report does not say). observed: what the report "
          "says happened. expected: what the report says should have happened (empty if it does not say). "
          "evidence: the concrete details the report gives (values, messages, elements); empty if none. "
          "A report that says everything passed and describes no issue gives an empty list.")


def req_text(steps):
    return "\n".join(f"{i}. {s['action']}\n   Expected: {s.get('expectation') or '(none given)'}" for i, s in enumerate(steps, 1))


def main():
    import ollama
    if sys.platform == "win32" and not sys.flags.utf8_mode:
        import subprocess
        sys.exit(subprocess.call([sys.executable, "-X", "utf8", *sys.argv]))
    client = ollama.Client(host=HOST, timeout=900)
    digest = next((m["digest"] for m in client.list()["models"] if m["model"] in (MODEL, MODEL + ":latest")), None)
    if not digest:
        sys.exit(f"{MODEL} is not in Ollama: run `docker exec ollama ollama pull {MODEL}` first")
    originals = json.loads((ROOT / "runs" / "originals.json").read_text(encoding="utf-8"))
    variants = {v["variant_id"]: v for v in (json.loads(l) for l in (ROOT / "study" / "variants_final.jsonl").read_text(encoding="utf-8").splitlines() if l.strip())}
    latest = {}
    for line in (ROOT / "runs" / "results.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line); latest[r["run_id"]] = r
    todo = [r for r in latest.values() if r["condition"] == "AA" and r["status"] != "infra_error" and r.get("final")]
    done = set()
    if OUT.exists():
        done = {json.loads(l)["run_id"] for l in OUT.read_text(encoding="utf-8").splitlines() if l.strip()}
    todo = [r for r in todo if r["run_id"] not in done]
    print(f"{MODEL} {digest[:12]}: {len(todo)} AA reports to parse ({len(done)} done)", flush=True)
    for i, r in enumerate(sorted(todo, key=lambda r: r["run_id"]), 1):
        steps = originals[f"{r['app']}/{r['task']}"]["steps"] if r["version"] == "original" else variants[r["version"]]["steps"]
        f = r["final"]
        report = f"Verdict: {f.get('verdict')}. Failed step: {f.get('failed_step')}.\n{f.get('report', '')}"
        user = f"Requirement:\n{req_text(steps)}\n\nTester's report:\n{report}"
        t0 = time.perf_counter()
        resp = client.chat(model=MODEL, messages=[{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}],
                           format=SCHEMA, options={"temperature": 0, "seed": SEED, "num_ctx": 8192})
        try:
            parsed = json.loads(resp["message"]["content"])
        except json.JSONDecodeError:
            parsed = {"findings": [], "unparsed": resp["message"]["content"]}
        rec = {"run_id": r["run_id"], "model": MODEL, "digest": digest, "findings": parsed.get("findings", []),
               "unparsed": parsed.get("unparsed"), "seconds": round(time.perf_counter() - t0, 1)}
        with OUT.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")
        print(f"[{i}/{len(todo)}] {r['run_id']}  {len(rec['findings'])} finding(s)  {rec['seconds']}s", flush=True)
    print(f"Done -> {OUT}")


if __name__ == "__main__":
    main()
