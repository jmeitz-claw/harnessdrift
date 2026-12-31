# HarnessDrift Lite

**Local-first behavioral drift detection, cause attribution, and opt-in Shared Drift Index for coding agents.**

Zero dependencies (Python 3.9+ stdlib only). Works with Claude Code, Codex CLI (including `.gz` and `.zst` archives), OpenCode, and generic OpenAI/Anthropic/SWE JSONL traces.

## What Lite Includes
- **Behavioral Fingerprinting (`harnessdrift fingerprint`):** Extracts 12 behavioral signals (tool calls, edit/read ratio, error retry rate, refusal rate, permission prompt rate, tokens, cache hit share, latency, test run rate, ClaimProof `unverified_done_claim`, and 6-category `tool_mix`).
- **Multivariate Change-Point Detection & Attribution (`harnessdrift analyze`):** Blended CUSUM + multivariate L2 fingerprint distance with permutation p-values, passive `task_mix_shift` control (repo & prompt-size shift), and evidence-backed cause attribution.
- **Paired Per-Task Comparison (`harnessdrift paired`):** Matches sessions on `task_id` / `prompt_hash` to isolate harness/model changes from task difficulty.
- **Opt-In Shared Drift Index (`harnessdrift share` / `harnessdrift world`):**
  - `share` prints the exact anonymized aggregate JSON payload (harness, version, model, ISO week, metric medians — never prompts, code, paths, repo names, or task text) and requires explicit `--yes` to upload.
  - `world` compares your local fingerprint against k-anonymous (`k >= 5`), outlier-trimmed global medians to answer **"is it me or everyone?"**.

## Measured Open-Source Benchmark (`nvidia/Open-SWE-Traces`)
- **Real paired cross-harness detection:** **10/10 (100.0%**, 95% CI `[72.3%, 100.0%]`)
- **Real unpaired cross-harness detection:** **9/10 (90.0%**, 95% CI `[59.6%, 98.2%]`)
- **False-positive rate on 60 stable timelines:** **2/60 (3.33%**, 95% CI `[0.9%, 11.4%]`; **0/45** on shuffled timelines)
- **Attribution accuracy on 88 real labeled cases:** **81/88 (92.0%**, ECE **0.0314**)

## Install

PyPI is not live yet. Install this release from GitHub:

```bash
pip install git+https://github.com/jmeitz-claw/harnessdrift.git@v1.1.0
```

## Quickstart
```bash
# Analyze a session log directory
harnessdrift analyze ./sessions/ --format markdown

# Paired comparison on shared tasks
harnessdrift paired --baseline ./before/ --candidate ./after/

# Preview anonymized Shared Drift Index payload (dry-run by default)
harnessdrift share ./sessions/

# Compare local drift against the Shared Drift Index
# Default index: https://harnessdrift-index.j-meitz.workers.dev
# Override with --endpoint or HARNESSDRIFT_INDEX_URL
harnessdrift world ./sessions/
```

## Upgrade to HarnessDrift Pro ($19)
Need **HarnessBisect** (O(log N) side-by-side version bisection across real harness releases), **AliasWatch** (silent alias re-point detection), **Model Retirement Calendar**, **A/B Isolation Replay**, **Ground-Truth Calibration Reports (`harnessdrift calibrate`)**, and **Standalone HTML Reports**? Get [HarnessDrift Pro ($19)](https://meitzcraft7.gumroad.com/l/harnessdrift).

## License
MIT
