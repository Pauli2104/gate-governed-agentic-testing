# GATE: Governed Agentic Testing of New Features under Requirement Ambiguity

Replication package for a controlled experiment on how LLM-based testing agents
handle ambiguous, incomplete and inconsistent requirements when testing new
features of web applications.

- **Benchmark:** [WebTestPilot](https://github.com/code-philia/WebTestPilot) (runner commit `26ed5ad`) with its benchmark (CC BY 4.0, commit `b3055bf`): Indico, Invoice Ninja, PrestaShop (confirmatory) and BookStack (pilot only).
- **Model:** qwen3:8b via Ollama (digest `500a1f06…`), temperature 0, used for the agent and the clarifier, run locally on a laptop without a GPU.
- **Design:** 4 approaches × 30 requirements × 4 versions × 2 bug states, plus 10% repetitions = **1,104 runs** (30 Oct – 8 Dec 2026).
- **Preregistration:** OSF, DOI: _to be added_ (a retrospective registration of the plan frozen on 30 October 2026; see `data/runs/freeze.json`).

## Approaches

| Code | Approach | What differs |
|---|---|---|
| S | Static LLM generation | One model call writes a test plan, which runs unchanged |
| AA | Autonomous agent | Acts and observes; finishes with verdict, failed step, free-text report and severity |
| GQ | Governed, question first | Typed findings with oracle status and evidence; may raise a requirement question; no severity |
| GQC | Governed + clarification | As GQ, plus up to 3 questions answered by a clarifier that sees only the original requirement |

## Repository layout

```
harness/      gate.py (frozen runner), quickcheck.py (stack check), sources.lock.json
study/        task draw rules and selected tasks, the 90 requirement variants, variant review log
study/tools/  scripts that built the review and rating sheets, bugs.py (bug descriptions)
validation/   the two blind raters' variant ratings and the keep/exclude decisions
data/runs/    freeze record, run matrix, one JSON line per run attempt, per-step logs,
              original requirements, AA reports parsed into the finding schema
data/pilot/   BookStack pilot matrix and results (harness tuning only, never analysed)
analysis/     scoring and analysis scripts with their outputs
```

## Integrity check

The runner refuses a confirmatory run when any frozen hash differs. Check them with:

```bash
sha256sum harness/gate.py data/runs/matrix.csv study/variants_final.jsonl
```

| File | SHA-256 |
|---|---|
| `harness/gate.py` | `a71095da3eaabe6255a04dc6e0f260ac2efe276ebdd2474dcf9e457c0612aad9` |
| prompts, schemas and limits (computed by `gate.py`) | `125c130aec427294e6167d3e0c736959a388236dc6fa941def285346d433b6f9` |
| `data/runs/matrix.csv` | `74fa84b9bcfeb2cdc597ae92bc97c7e35b285dc314e4127dd0e940f8173f8583` |
| `study/variants_final.jsonl` | `e0b05b08c5f1e318014acf8a02aca9e9ddece9a92543dd03ab2e351444a20e28` |

## Reproducing the analysis (no Docker or model needed)

Requires Python 3.10+ with `numpy` and `scipy` (`openpyxl` for the hand-check sheet).

```bash
pip install -r requirements.txt
python analysis/score_runs.py data/runs study validation/variant_validation_decisions.csv study/tools/bugs.py analysis/scored_runs.csv
python analysis/analyse.py analysis/scored_runs.csv analysis/results_summary.json
```

Both commands reproduce the committed `scored_runs.csv` and `results_summary.json` exactly.

**Scoring.** Each run is scored automatically from the harness's recorded ending, using the
registered bug-relation table and the raters' bug relation for each variant. Human outcome
labelling, as originally planned, was not carried out; this is a declared deviation. A random sample
of 100 runs (`build_handcheck.py`, seed 20261209) is checked by hand.

**Statistics.** Per-contrast logistic mixed model (requirement random intercept), fitted by
maximum likelihood with 20-point Gauss–Hermite quadrature; exact one-sided McNemar test as the
registered fallback; Holm correction across H1–H3; Fleiss' kappa for repeatability.

## Re-running the experiment

1. Clone WebTestPilot at commit `26ed5ad8f4f4325bfb47c44e2c796ad2dd6cc559` with the benchmark submodule at `b3055bf7b119dae648f7cddc96973e0a4ee8bb97`, and follow its setup.
2. Copy `harness/gate.py` (unchanged, so its hash still matches) into the root of that clone, and copy `data/runs/` and `study/` into `runs/` and `study/` there.
3. Start Docker and Ollama, and pull `qwen3:8b`, checking that the digest is `500a1f06…`.
4. Run `python gate.py run --agent-model qwen3:8b --aux-model qwen3:8b --variants study/variants_final.jsonl --app <app>`, one application at a time. Run `python gate.py --help` for all commands.

Each run takes about 4–12 minutes on a CPU-only laptop; the full matrix took about 221 hours.

## Notes on the data

- `data/runs/results.jsonl` has one line per **attempt** (1,319 lines). Runs that failed on infrastructure were repeated from a fresh stack. Use the last attempt per `run_id`; every one of the 1,104 runs has a final non-infrastructure ending.
- 77 runs needed more than one attempt. In 68 of them, all three planned attempts ended in infrastructure errors, and a fourth attempt was made later with `--retry-errors`. The frozen plan says such runs are excluded after three attempts, so this is a declared deviation: the fourth-attempt results are kept. Excluding these 68 runs changes no conclusion (Holm-adjusted p: H1 0.039 instead of 0.037, H2 0.023, H3 0.82 instead of 0.84).
- `bug_fired` comes from the bug script's own session-storage record.
- Per-run trace folders (page snapshots and screenshots) are not included because of their size.
- Mistral 7B Instruct v0.3 (digest `6577803a…`) was used to draft variant candidates and to parse AA free-text reports (`analysis/parse_aa.py`).

## Licence

Code: MIT (`LICENSE`). Data, variants and ratings: CC BY 4.0 (`LICENSE-DATA`). The requirements and
bug descriptions derive from the WebTestPilot benchmark (CC BY 4.0); please cite it as well.

## Citation

See `CITATION.cff`. Paper under review; the reference will be added on acceptance.
