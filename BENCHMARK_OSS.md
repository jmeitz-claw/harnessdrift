# HarnessDrift — Open-Source Benchmark & Labeled Ground-Truth Corpus

All measurements below were run locally with zero paid API calls on real public trajectories from [`nvidia/Open-SWE-Traces`](https://huggingface.co/datasets/nvidia/Open-SWE-Traces), matched real SWE-bench tasks across 5 harnesses, and real side-by-side OpenCode releases running against a local `llama-cpp-python` server (`Qwen2.5-0.5B-Instruct-Q4_K_M`). **Real cases and controlled-overlay cases are strictly separated.**

---

## 1. Detection Power — Before vs. After (Part A)

Upgraded `detector.py` and `paired.py` to include all 6 `tool_mix` proportions (`read`, `edit`, `exec`, `search`, `test`, `other`) and a blended top-3 CUSUM + standardized multivariate L2 fingerprint distance (`0.65 * top_mean + 0.35 * l2_norm`).

| Benchmark Slice | Evidence Tier | Before | After | 95% Wilson CI (After) |
|---|---|---:|---:|---|
| **Paired cross-harness switches** (55 real matched SWE traces, 8–12 shared `instance_id`s/pair across `claudecode`, `opencode`, `openhands`, `sweagent`, `minisweagent`) | **Real** | Not measured | **10 / 10 (100.0%)** | `[72.25%, 100.00%]` |
| **Unpaired cross-harness switches** (300 real public `Open-SWE-Traces`, v2.0 pairs) | **Real** | 5 / 10 (50.0%) | **9 / 10 (90.0%)** | `[59.58%, 98.21%]` |
| **Unpaired cross-version switches** (`Open-SWE-Traces` v1.0 → v2.0) | **Real** | 1 / 7 (14.3%) | **1 / 7 (14.3%)** | `[2.57%, 51.31%]` |
| **False-positive rate on 60 stable same-config timelines** (15 original + 45 shuffled) | **Real** | 2 / 60 (3.33%) | **2 / 60 (3.33%)** | `[0.92%, 11.36%]` |
| **False-positive rate on 45 randomly shuffled stable timelines** | **Real** | 0 / 45 (0.00%) | **0 / 45 (0.00%)** | `[0.00%, 7.87%]` |

**Honest takeaway:** On real paired tasks (same `instance_id`), detection is **10/10 (100.0%)** with effect sizes `dz = 1.78..3.11`. On unpaired timelines, cross-harness detection jumped from **50% → 90%** with zero increase in false positives (**3.33%**). Subtle minor-version changes on unpaired, heterogeneous repos (`1/7`) remain hard without paired tasks or HarnessBisect — which is exactly why Pro ships `harnessdrift bisect`.

---

## 2. Real Multi-Release HarnessBisect (Part B, Pro)

Installed **4 real `opencode-ai` releases** side-by-side in an isolated directory (`shell=False`, atomic per-version disk cache & resume, 30s per-task timeout) and evaluated a fixed 3-task suite (`math_add`, `ping_pong`, `py_len`) against local `Qwen2.5-0.5B-Instruct-Q4_K_M` via `llama-cpp-python` at **$0.00 cost** (`benchmark/results/opencode_real_bisect.json`):

| OpenCode Release | Pass Rate | Mean Latency | Mean Output Chars | Mean Events | Error Rate |
|---|---:|---:|---:|---:|---:|
| `1.18.29` | 100.0% (3/3) | 16,222.9 ms | 3.0 | 3.0 | 0.0% |
| `1.18.30` | 100.0% (3/3) | 15,355.7 ms | 3.0 | 3.0 | 0.0% |
| `1.19.0` | 100.0% (3/3) | 16,242.9 ms | 3.0 | 3.0 | 0.0% |
| `1.19.6` | 100.0% (3/3) | 14,657.9 ms | 3.0 | 3.0 | 0.0% |

- **Bisect outcome:** `no_regression_detected` (`within_tolerance`, latency improved by `-9.6%` from `1.18.29` to `1.19.6`), short-circuiting in **2 endpoint evaluations**.
- **Resume-from-cache verification:** Immediate re-run achieved `resume_all_cached = true` with zero subprocess calls.
- **Controlled O(log N) regression test (unit suite):** On a 7-version range (`1.0.0..1.6.0`) with a regression introduced at `1.3.0`, `run_harness_bisect` pinpointed `first_bad_version = 1.3.0` (`last_good_version = 1.2.0`) in fewer than 7 evaluations.

---

## 3. Shared Drift Index Local End-to-End Test (Part C, Lite + Pro)

Tested `harnessdrift share` / `harnessdrift world` against a local stdlib SQLite server (`worker/local_server.py`) implementing the exact Cloudflare Worker + D1 API (`worker/src/index.js`, `worker/schema.sql`, **not deployed**):

- **Demo seed:** Seeded all **300 public `Open-SWE-Traces`** (15 slices → 225 cells, clearly labeled `demo: true`).
- **Matching local stack:** Returned `global_shift_matches_you` (`contributors = 5`, `demo_contributors = 5`, `mean_normalized_dev = 0.041`).
- **Divergent local stack:** Returned `local_outlier` (`mean_normalized_dev = 9.398`, `max_normalized_dev = 97.165`).
- **Poisoning resistance:** An extreme attacker submission (`tool_calls = 999999.0`) shifted the 10% trimmed median on `v2.0/claudecode` only from `39.5` to `40.25` (and stayed exactly `6.0` in the 10-contributor unit test).
- **k-anonymity (`k = 5`):** A cell with 2 contributors returned `suppressed_k_anonymity` with **zero metrics leaked**.
- **Rate limiting & privacy:** Daily cap returns `HTTP 429`; strict allowlist rejects any `prompt`, `code`, `repo`, `path`, or `session_id` key with `HTTP 400`; `harnessdrift share` prints the exact JSON payload and refuses to upload without explicit `--yes`.

---

## 4. Labeled Ground-Truth Corpus, Confusion Matrix & Calibration (Part D, Pro)

Assembled a **103-case labeled ground-truth corpus** (`benchmark/results/ground_truth_corpus.json`, generated by `benchmark/build_ground_truth_corpus.py`):
- **88 Real cases:** 10 unpaired cross-harness switches, 7 unpaired cross-version switches, 10 real paired cross-harness switches, 1 real 4-release OpenCode HarnessBisect result, and 60 real stable same-config timelines.
- **15 Controlled-overlay cases** (explicitly labeled `evidence_tier = "controlled"`, using hypothetical `example-model-a` / `example-model-b` and `example-latest`): 5 `task_mix_shift`, 5 `model_swap`, 5 `alias_switch`.

### Overall Accuracy by Evidence Tier
- **All 103 cases:** **94 / 103 (91.3%, 95% Wilson CI `[84.2%, 95.3%]`)**
- **Real cases only (88):** **81 / 88 (92.0%, 95% Wilson CI `[84.5%, 96.1%]`)**
- **Controlled cases only (15):** **13 / 15 (86.7%, 95% Wilson CI `[62.1%, 96.3%]`)**

### Per-Cause Precision, Recall & F1

| True Cause | Evidence Tier | Support | Precision | Recall | F1 |
|---|---|---:|---:|---:|---:|
| `harness_update` | Real | 27 | 100.0% | 81.5% (22/27) | 89.8% |
| `stable_negative` | Real | 61 | 90.8% | 96.7% (59/61) | 93.7% |
| `alias_switch` | Controlled | 5 | 100.0% | 100.0% (5/5) | 100.0% |
| `task_mix_shift` | Controlled | 5 | 71.4% | 100.0% (5/5) | 83.3% |
| `model_swap` | Controlled | 5 | 100.0% | 60.0% (3/5) | 75.0% |

### Confusion Matrix (Rows = True Cause, Columns = Predicted Cause)

| True \ Predicted | `harness_update` | `stable_negative` | `task_mix_shift` | `model_swap` | `alias_switch` | `likely_server_side_change` |
|---|---:|---:|---:|---:|---:|---:|
| **`harness_update`** (real) | **22** | 5 | 0 | 0 | 0 | 0 |
| **`stable_negative`** (real) | 0 | **59** | 2 | 0 | 0 | 0 |
| **`task_mix_shift`** (ctrl) | 0 | 0 | **5** | 0 | 0 | 0 |
| **`model_swap`** (ctrl) | 0 | 1 | 0 | **3** | 0 | 1 |
| **`alias_switch`** (ctrl) | 0 | 0 | 0 | 0 | **5** | 0 |

### Confidence Calibration
- **Expected Calibration Error (ECE):** **0.0314** (3.1 percentage points)
- **Brier score:** **0.0749**

| Stated Confidence Bin | Cases | Mean Confidence | Empirical Accuracy | Calibration Gap |
|---|---:|---:|---:|---:|
| `0.70–0.85` | 12 | 78.8% | 75.0% | 3.8% |
| `0.85–0.95` | 91 | 90.3% | 93.4% | 3.0% |

### Corpus JSON Schema
```json
{
  "case_id": "real_cross_harness:claudecode->opencode",
  "true_cause": "harness_update",
  "predicted_cause": "harness_update",
  "confidence": 0.9,
  "evidence_tier": "real"
}
```
Run `harnessdrift calibrate --corpus benchmark/results/ground_truth_corpus.json --format markdown` (Pro) to reproduce this report.
