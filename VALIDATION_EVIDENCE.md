# BlindSpot Hunter — Validation Evidence & Engineering Log

This document records automated test results, independent validator rejection logs, live VLM failure cases, and manual engineering fixes caught and resolved during development.

---

## 1. Automated Verification Matrix (`pytest` + Frontend Build)

- **Command:** `PYTHONPATH=src .venv/bin/pytest -v`
- **Latest Result:** **`19 passed, 3 warnings in 106.95s`**
- **Test Suites:**
  - [tests/test_generators_and_validator.py](tests/test_generators_and_validator.py): Causal invariants (`GT(A) != GT(B)`, `GT(A) == GT(C)`), `ocr_labels_omitted=True`, `unique_image_ratio == 1.0`, and intentional invalid candidate rejections.
  - [tests/test_evidence_and_calibration.py](tests/test_evidence_and_calibration.py): Coordinate scaling (`[0,1]` & `[0,1000]`), deterministic scoring, full-image cheat rejection (`>72%`), `EVS`/`EAS`/`ECE`/Selective Risk, post-render perceptual near-duplicate checks, 4-way failure classification, and `/api/eval-evidence`.
  - [tests/test_metrics_and_cache.py](tests/test_metrics_and_cache.py): SQLite cache roundtrip, answer normalization, `TCS` vs `CPR` distinction, and mock `429` retry + Gemini `thinkingConfig` verification.
  - [tests/test_adaptive_search.py](tests/test_adaptive_search.py): 1D monotonic binary search, multi-seed Exp 3, Exp 5 held-out generalization, 15-chart CC-BY pilot, and `--live-budget` temp cleanup.
  - [tests/test_api.py](tests/test_api.py): FastAPI `/api/health`, `/api/overview`, `/api/live-triplet` (including `< 2px` rejection), `/api/eval-triplet`, `/api/eval-evidence`, and `/api/hunt-1d`.
  - [tests/test_streamlit_ui.py](tests/test_streamlit_ui.py): Headless Streamlit `AppTest` rendering across all 5 tabs and live triplet query execution.
- **Frontend Production Build:** `cd frontend && npm run build` (`tsc -b && vite build`) $\rightarrow$ **`built in 5.91s`** (Vanta.js Aurora Fog bundle + GSAP, zero TypeScript errors).

---

## 2. Experiment 1 — Independent Validator Rejection Log

From [outputs/dataset_manifest.json](outputs/dataset_manifest.json) (`27` generated candidates $\rightarrow$ `23` accepted, `4` rejected, `85.19%` acceptance rate):

| Rejected Candidate ID | Rejection Reason Caught by [validator.py](src/blindspot_hunter/validator.py) |
| :--- | :--- |
| `topo_intersection_vs_nearmiss_001` *(natural random sample)* | Near-miss clearance `1.60px` is below the `2.0px` human-legible floor on Baseline A & Nuisance C. |
| `topo_gap_vs_connected_991` *(stress check)* | Disconnected gap `0.40px < 2.0px` floor; Meaningful B byte-identical to Baseline. |
| `topo_intersection_vs_nearmiss_992` *(stress check)* | WCAG contrast `1.05` / `1.01 < 3.0` minimum graphical object contrast. |
| `chart_close_bars_993` *(stress check)* | Bar height delta `0.80 < 2.5` units (visually ambiguous without bar-top labels). |

---

## 3. Observed Live VLM Failure Cases (`API errors: 0`)

### 3.1 Synthetic Causal Triplet Failures ([outputs/causal_eval_results.json](outputs/causal_eval_results.json))
1. **`gemini-3.1-flash-lite` — `chart_truncated_axis_001` (Baseline & Nuisance Failure):**
   - Baseline (A): `No` (expected `Yes`, `FAIL`) | Nuisance (C): `No` (expected `Yes`, `FAIL`).
2. **`gemini-3.1-flash-lite` — `chart_truncated_axis_002` (Prior Bias Failure):**
   - Baseline (A): `No` (`PASS`) | **Meaningful (B): `No` (expected `Yes`, `FAIL`)** — failed to flip when true value ratio crossed $\ge 2\times$.
*(Note: Earlier pre-upgrade runs also observed 1 nuisance drift on `gemini-3.5-flash-lite` `topo_enclosure_check_002`; after upgrading Nuisance `C` to high-contrast `VARIANT-C` framing, `gemini-3.5-flash-lite` achieved `100%` on the 23 synthetic triplets while still failing `real_09` in the real-world pilot.)*

### 3.2 Real-World 15-Chart CC-BY Pilot Failure ([outputs/pilot_report.json](outputs/pilot_report.json))
- **`gemini-3.5-flash-lite` — `real_09`** (*Our World in Data — Urban and rural population, India*):
  - Question: *"In 2025, is India's rural population at least double (2x or more) its urban population?"*
  - Official CSV Ground Truth: **`No`** (`Rural = 941.4M`, `Urban = 522.4M`, ratio `1.80x < 2.0x`).
  - Live Model Prediction: **`Yes`** (visual ratio overestimation matching synthetic `truncated_axis` taxonomy).

### 3.3 Live Visual Evidence & 4-Way Diagnosis ([outputs/evidence_calibration.json](outputs/evidence_calibration.json))
- **`gemini-3.1-flash-lite`** (`Answer=94.4%` vs `EVS=61.1%` vs `EAS=55.6%`):
  - **`reasoning_failure` (`truncated_axis` Meaningful `B`):** Correctly localized the decisive Y-axis/bar region (`evidence_valid=True`), yet still answered `No` instead of `Yes` (`>= 2x`).
  - **`nuisance_sensitivity` (`truncated_axis` Nuisance `C`):** Lost valid visual localization under irrelevant style/palette shift while Baseline answered right.
  - **`ungrounded_correct_guess` (`Demo C`, `6` family items + `1` nuisance):** Returned correct labels across `legend_swap`, `close_bars`, and `truncated_axis` without valid visual localization (`ECE = 0.0556`, `Brier = 0.0556`).
- **`gemini-3.5-flash-lite`** (`Answer=100.0%`, `EVS=94.4%`, `EAS=94.4%`): `17` grounded perceptions and `1` ungrounded guess (`truncated_axis` Meaningful `B` cited a trivial full-image box covering `> 72%` of canvas, rejected by `score_visual_evidence`).

---

## 4. Documented Manual Engineering Fixes

1. **Shapely `flat`-cap Gap Offset Bug (`topology.py`):**
   - *Symptom:* `test_validator_rejects_invalid_candidates` passed `gap_px=0.4`, yet `gap_actual_px` measured `> 2.0px` and escaped rejection.
   - *Root Cause:* `LineString.buffer(..., cap_style="flat")` ends flush at endpoints, so adding `stroke_px` to `half_center_dist` widened gaps by an extra `stroke_px` (~10px).
   - *Fix:* Replaced angled midpoints with a horizontal bridge segment around `(mid_x, mid_y)`, set `half_gap = gap_px / 2.0`, and rendered exact Shapely buffer exteriors via `draw.polygon()`.
2. **Gemini Model Availability & `thinkingConfig` Compatibility (`models.py`):**
   - *Symptom:* `gemini-2.5-flash` returned `404` on the provided key, and `thinkingConfig: {"thinkingBudget": 0}` returned `400 INVALID_ARGUMENT` on `gemini-3.5-flash-lite`.
   - *Fix:* Scoped `thinkingConfig` strictly to `2.5` models, raised `maxOutputTokens` to `512` so reasoning signatures do not truncate short answers, and evaluated active `gemini-3.5-flash-lite` and `gemini-3.1-flash-lite`.
3. **Our World in Data Map-Tab Redirect (`data/real_pilot/`):**
   - *Symptom:* Visual inspection of `real_01.png` showed an OWID choropleth world map instead of a time-series chart.
   - *Fix:* Appended `tab=chart` to OWID grapher URLs and visually verified PNGs alongside CSV ground truth.
4. **Rate-Limit `429` Burst Recovery (`models.py`, `cli.py`, `adaptive_search.py`):**
   - *Symptom:* Concurrent `max_workers=3` triggered `17` HTTP `429` errors out of `138` Exp 2 requests on free-tier quotas.
   - *Fix:* Defaulted `BLINDSPOT_CONCURRENCY=1` with `0.8s` pacing and `5`-retry exponential backoff (`3s * 2^attempt`), recovering all `17` failed entries via SQLite cache (`0` final API errors).
5. **Streamlit Editable Import Path (`app_streamlit.py`):**
   - *Symptom:* Running `.venv/bin/streamlit run app_streamlit.py` without `PYTHONPATH=src` raised `ModuleNotFoundError: No module named 'blindspot_hunter'`.
   - *Fix:* Installed package in editable mode (`uv pip install --no-deps -e .`) and added `SRC_DIR` `sys.path` fallback at the top of `app_streamlit.py`.
