# BlindSpot Hunter

**Causal Perception Forensics & Adaptive Failure Boundary Discovery for Vision-Language Models**

> *Don't just test what a model sees. Discover where its vision stops being reliable.*

---

## Core Architecture (Experiments 1–5)

> Full design rationale and validation logs are documented in [TECHNICAL_REPORT.md](TECHNICAL_REPORT.md) and [VALIDATION_EVIDENCE.md](VALIDATION_EVIDENCE.md).

1. **Experiment 1 — Ground-Truth Validity, Rejection Audit & Diversity**
   - **Domain A — Visual Topology** ([topology.py](src/blindspot_hunter/generators/topology.py)): `gap_vs_connected`, `intersection_vs_nearmiss`, and `enclosure_check` — ground truth computed deterministically via `shapely`, with polygons rendered directly from Shapely buffers.
   - **Domain B — Chart Understanding** ([charts.py](src/blindspot_hunter/generators/charts.py)): `legend_swap`, `truncated_axis`, and `close_bars` — direct bar-top numeric labels are omitted (`ocr_labels_omitted=True`) to eliminate OCR shortcuts.
   - **Independent Validator** ([validator.py](src/blindspot_hunter/validator.py), [interventions.py](src/blindspot_hunter/interventions.py)): Enforces image integrity, WCAG 2.1 contrast ($\ge 3.0$), sub-pixel legibility floors, `(Baseline A, Meaningful B, Nuisance C)` causal invariants, and SHA-256 uniqueness auditing.
2. **Experiment 2 — Counterfactual Causal Reliability** ([metrics.py](src/blindspot_hunter/metrics.py), [models.py](src/blindspot_hunter/models.py), [cache.py](src/blindspot_hunter/cache.py))
   - Evaluates `(Baseline A, Meaningful B, Nuisance C)` intervention families with repeated-trial stability checks and SQLite disk caching (`outputs/vlm_cache.sqlite`), plus exponential backoff retry on HTTP `429`/`5xx`.
   - Strictly separates **`TCS`** (`A & B` pair consistency) from **`CPR`** (`A & B & C` full causal triplet consistency), alongside **`IS`** (Intervention Sensitivity), **`NI`** (Nuisance Invariance), **`Prior Bias Rate`**, **95% Wilson Score CIs**, and **Failure Fingerprint Taxonomy**.
3. **Experiment 3 — Adaptive Failure-Boundary Discovery** ([adaptive_search.py](src/blindspot_hunter/adaptive_search.py))
   - Combines **1D Monotonic Binary Search** (when endpoint monotonicity is empirically verified) with **2D Gaussian Process Straddle Level-Set Search** ($\alpha(\theta) = 1.96\,\sigma(\theta) - |\mu(\theta) - \tau|$) across Topology and Charts.
   - Compares **Fixed Grid** vs **Random Sampling** vs **Adaptive Straddle** using **AU-BEQC** (Area Under Boundary-Error-vs-Query Curve), queries-to-tolerance, and multi-seed mean $\pm$ std repeatability.
4. **Experiment 4 — Synthetic-to-Real Transfer Pilot (15 CC-BY 4.0 Charts)** ([pilot.py](src/blindspot_hunter/pilot.py), [manifest.json](data/real_pilot/manifest.json))
   - Evaluates 15 documented open-access *Our World in Data* charts (`CC-BY 4.0`) verified against their official CSV tables and visual inspection.
5. **Experiment 5 — Held-Out Generalization** ([adaptive_search.py](src/blindspot_hunter/adaptive_search.py))
   - Evaluates the GP failure-boundary model on unseen parameter configurations, reporting **Calibration MAE**, **Brier Score**, and **Failure-Region Classification Accuracy**.
6. **Perceptual Robustness Atlas & 5-Tab Live Interactive Lab** ([atlas.py](src/blindspot_hunter/atlas.py), [app_streamlit.py](app_streamlit.py))
   - Generates a standalone HTML report (`outputs/atlas/robustness_atlas.html`) and publication PNGs, plus a **5-tab interactive Streamlit application** for real-time parameter tweaking, live validator rejection testing, live VLM probing, 1D boundary hunting, real-world pilot filtering, and custom image uploads.

---

## Measured Live VLM Results (`--live-budget`, `API errors: 0`)

Evaluated on live Gemini API endpoints (`gemini-3.5-flash-lite` and `gemini-3.1-flash-lite`) with `23` accepted causal families (`69` tasks, `100%` unique SHA-256 images) and `4` validator-rejected candidates:

| Experiment / Metric | `gemini-3.5-flash-lite` | `gemini-3.1-flash-lite` | Key Takeaway |
| :--- | :---: | :---: | :--- |
| **Exp 2 — Overall Baseline (A)** | `100.0%` | `95.7%` | Strong baseline performance |
| **Exp 2 — Overall TCS (A&B) / CPR (A&B&C)** | `100.0%` / `100.0%` | `91.3%` / `91.3%` | `3.5` passes all `23` triplets; `3.1` drops on `truncated_axis` |
| **Exp 2 — Charts CPR (A&B&C)** | `100.0%` | **`83.3%`** | Fails `chart_truncated_axis` on Meaningful (B) & Nuisance (C) |
| **Exp 3 — 1D Monotonic Cliff (`gap_vs_connected`)** | `3.49 px` | `3.33 px` | Monotonicity verified in 8 queries each |
| **Exp 3 — 2D Topology AU-BEQC (`seeds=[42,43]`, Adp vs Grid)** | `0.220±0.000` vs `0.173` | `0.183±0.003` vs `0.173` | Adaptive contour maps boundary at $\tau = 0.80$ |
| **Exp 5 — Held-Out Region Accuracy (Topology / Charts)** | `75%` / `100%` | `75%` / `100%` | GP boundary generalizes to unseen configs |
| **Exp 4 — Real-World 15-Chart CC-BY Pilot** | `14/15` (`93.3%`, CI `[70.2%, 98.8%]`) | `15/15` (`100.0%`, CI `[79.6%, 100.0%]`) | `gemini-3.5-flash-lite` failed `real_09` ratio check (`1.80x < 2x`) |

*Note: Offline calibrated reference profiles (`sim-prior-heavy`, `sim-high-res`) remain available for zero-cost multi-seed experimentation and CI testing and are always strictly labeled `is_simulated=True`.*

---

## Quickstart

### 1. Install Dependencies (Backend + React Frontend)

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -e ".[dev]" fastapi
cd frontend && npm install && cd ..
```

### 2. Launch the Interactive React Dashboard (Recommended)

```bash
# Terminal 1: FastAPI backend (port 8000)
export GEMINI_API_KEY="your-key"
.venv/bin/uvicorn blindspot_hunter.api:app --host 127.0.0.1 --port 8000

# Terminal 2: Vite React frontend (port 5173)
cd frontend && npm run dev -- --port 5173
```

Open `http://localhost:5173` (or run `.venv/bin/streamlit run app_streamlit.py` for the Streamlit explorer).

Inside the UI you can:
- **Tab 1:** Inspect Exp 1–5 metrics, rejection audit, and saved triplets.
- **Tab 2:** Adjust `gap_px`, `clearance_px`, `bar_gap_delta`, `y_min`, or `delta` live (including below legibility thresholds to watch Module 3 reject invalid tasks) and query any VLM on `(A, B, C)` in real time.
- **Tab 3:** View 2D GP Straddle boundary contours and run a live 1D breaking-point binary search.
- **Tab 4:** Filter the 15 verified *Our World in Data* CC-BY charts by model and Pass/Fail outcome.
- **Tab 5:** Upload any custom PNG/JPG chart or diagram to probe a VLM live.

### 3. CLI Usage

```bash
# Generate & validate causal families only (Exp 1)
PYTHONPATH=src .venv/bin/python -m blindspot_hunter.cli generate --families-per-subtask 4

# Run Real-World 15-Chart CC-BY Pilot only (Exp 4)
PYTHONPATH=src .venv/bin/python -m blindspot_hunter.cli pilot --models gemini-3.5-flash-lite gemini-3.1-flash-lite

# Run full Experiments 1-5 on live models (lean quota-friendly preset)
export GEMINI_API_KEY="your-key"
PYTHONPATH=src .venv/bin/python -m blindspot_hunter.cli run-all --live-budget --models gemini-3.5-flash-lite gemini-3.1-flash-lite

# Run full multi-seed sweep on offline calibrated reference profiles
PYTHONPATH=src .venv/bin/python -m blindspot_hunter.cli run-all --models sim-prior-heavy sim-high-res
```

Open the standalone HTML report directly at `outputs/atlas/robustness_atlas.html`.

---

## Tests

```bash
PYTHONPATH=src .venv/bin/pytest -v
```

---

## Limitations & Research Integrity

- All metrics measure observable model responses and do not claim internal neural mechanisms.
- The 15-chart CC-BY pilot (`data/real_pilot/manifest.json`) is an exploratory transfer study rather than a claim of broad real-world generalization across all domains.
- Live VLM measurements and calibrated offline simulator outputs (`sim-*`) are strictly separated and labeled across all logs, JSON outputs, and Atlas views.
