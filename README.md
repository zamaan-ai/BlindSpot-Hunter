# BlindSpot Hunter

[![Track](https://img.shields.io/badge/Innodata_AI_Hackathon-Track_2:_Visual_Task_Factory-F59E0B?style=flat-square)](#)
[![License: MIT](https://img.shields.io/badge/License-MIT-10B981?style=flat-square)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3B82F6?style=flat-square)](pyproject.toml)
[![Frontend: React 19 + Vite](https://img.shields.io/badge/Frontend-React_19_%2B_Vite-8B5CF6?style=flat-square)](frontend/package.json)
[![Tests](https://img.shields.io/badge/pytest-19_passed-22C55E?style=flat-square)](tests/)

**Causal Perception Forensics & Adaptive Failure-Boundary Discovery for Vision-Language Models**

> *Don't just test what a model sees. Discover where its vision stops being reliable.*

BlindSpot Hunter replaces brittle static accuracy checks with **3-way counterfactual causal triplets** `(Baseline A, Meaningful Intervention B, Nuisance Intervention C)`, **zero-LLM deterministic ground truth** (`shapely` geometry & `matplotlib` charts with bar-top OCR labels omitted), **Gaussian Process Straddle boundary hunting**, and a **15-chart real-world CC-BY transfer pilot** — surfaced through a FastAPI + React interactive forensics lab, Streamlit explorer, and standalone HTML Robustness Atlas.

<p align="center">
  <img src="docs/screenshots/dashboard_hero_fog.png" alt="BlindSpot Hunter Vanta.js Aurora Fog Hero" width="100%" />
</p>

---

## System Architecture & Process Flow

<p align="center">
  <img src="docs/diagrams/architecture_diagram.png" alt="BlindSpot Hunter System Architecture" width="100%" />
</p>

<p align="center">
  <img src="docs/diagrams/process_flow_diagram.png" alt="BlindSpot Hunter End-to-End Causal Visual Task & Forensics Flow" width="100%" />
</p>

---

## Visual Causal Triplets in Action

Every evaluated family pairs three deterministic renders from a shared seed so models cannot rely on language priors or background heuristics:

### Domain A — Visual Topology (`topo_gap_vs_connected_000`)
| **Baseline (`A`)** — Disconnected (`GT: No`) | **Meaningful (`B`)** — Connected (`GT: Yes`) | **Nuisance (`C`)** — Grid/Tint Drift (`GT: No`) |
| :---: | :---: | :---: |
| <img src="outputs/images/topo_gap_vs_connected_000/topo_gap_vs_connected_000_A.png" width="240" alt="Topology Baseline A"/> | <img src="outputs/images/topo_gap_vs_connected_000/topo_gap_vs_connected_000_B.png" width="240" alt="Topology Meaningful B"/> | <img src="outputs/images/topo_gap_vs_connected_000/topo_gap_vs_connected_000_C.png" width="240" alt="Topology Nuisance C"/> |

### Domain B — Chart Understanding (`chart_truncated_axis_002`, Zero OCR Labels)
> On this exact family, `gemini-3.1-flash-lite` passed **Baseline (A)** (`No`) but failed **Meaningful (B)** (`No` when true ratio crossed `>= 2x`) — exposing **Prior Bias** rather than genuine visual comparison.

| **Baseline (`A`)** — Ratio `< 2x` (`GT: No`) | **Meaningful (`B`)** — Ratio `>= 2x` (`GT: Yes`) | **Nuisance (`C`)** — Palette/Style Drift (`GT: No`) |
| :---: | :---: | :---: |
| <img src="outputs/images/chart_truncated_axis_002/chart_truncated_axis_002_A.png" width="240" alt="Chart Baseline A"/> | <img src="outputs/images/chart_truncated_axis_002/chart_truncated_axis_002_B.png" width="240" alt="Chart Meaningful B"/> | <img src="outputs/images/chart_truncated_axis_002/chart_truncated_axis_002_C.png" width="240" alt="Chart Nuisance C"/> |

---

## Interactive Live Lab & Robustness Atlas

Inside the React dashboard (`http://localhost:5173`), users and evaluators can inspect Experiment 1–5 metrics, watch Module 3 reject invalid `< 2px` specs live, query real VLM endpoints in real time, run 1D monotonic boundary bisection, filter the 15 CC-BY real-world charts, and probe custom uploaded PNG/JPG diagrams.

| Overview Metrics (`Exp 1–5`) | Live Evidence Overlay & Demo C Detection (`EVS / EAS / ECE`) |
| :---: | :---: |
| <img src="docs/screenshots/dashboard_overview.png" width="420" alt="Dashboard Overview Metrics"/> | <img src="docs/screenshots/dashboard_evidence_overlay.png" width="420" alt="Live Evidence Overlay & Demo C Detection"/> |

---

## Measured Live VLM Results (`138` API Calls, `API errors: 0`)

Evaluated live on Google Gemini REST endpoints (`gemini-3.5-flash-lite` & `gemini-3.1-flash-lite`) across **`23` accepted causal families (`69` unique SHA-256 images)** and **`4` validator-rejected invalid candidates** ([outputs/causal_eval_results.json](outputs/causal_eval_results.json), [outputs/pilot_report.json](outputs/pilot_report.json)):

| Experiment / Metric | `gemini-3.5-flash-lite` | `gemini-3.1-flash-lite` | Key Finding |
| :--- | :---: | :---: | :--- |
| **Exp 2 — Overall Baseline (A)** | `100.0%` | `95.7%` | Strong baseline performance |
| **Exp 2 — Overall TCS (A&B) / CPR (A&B&C)** | `100.0%` / `100.0%` | `91.3%` / `91.3%` | `3.5` passes all `23` triplets; `3.1` drops on `truncated_axis` |
| **Exp 2 — Charts CPR (A&B&C)** | `100.0%` | **`83.3%`** | Fails `chart_truncated_axis` on Meaningful (`B`) & Nuisance (`C`) |
| **Exp 3 — 1D Monotonic Cliff (`gap_vs_connected`)** | `3.49 px` | `3.33 px` | Monotonicity verified in `8` queries per model |
| **Exp 3 — 2D Topology AU-BEQC (`seeds=[42,43]`, Adp vs Grid)** | `0.220±0.000` vs `0.173` | `0.183±0.003` vs `0.173` | GP Straddle maps level-set boundary at τ = 0.80 |
| **Exp 5 — Held-Out Region Accuracy (Topology / Charts)** | `75%` / `100%` | `75%` / `100%` | GP surrogate generalizes to unseen configs |
| **Exp 4 — Real-World 15-Chart CC-BY Pilot** | `14/15` (`93.3%`, CI `[70.2%, 98.8%]`) | `15/15` (`100.0%`, CI `[79.6%, 100.0%]`) | `gemini-3.5-flash-lite` failed `real_09` ratio check (`1.80x < 2x`) |
| **Evidence Engine — Answer Acc / `EVS` / `EAS` (`n=18`)** | `100.0%` / `94.4%` / **`94.4%`** | `94.4%` / `61.1%` / **`55.6%`** | `3.1` hit **`7/18` (`38.9%`)** "Right Answer, Wrong Evidence" (`Demo C`), `ECE=0.056` |

| Causal Metrics & Failure Taxonomy | 2D GP Straddle Failure Boundary (`gap_px × distractor_count`) |
| :---: | :---: |
| <img src="outputs/atlas/causal_metrics_comparison.png" width="420" alt="Causal Metrics Comparison"/> | <img src="outputs/atlas/adaptive_boundary_0.png" width="420" alt="2D GP Straddle Failure Boundary"/> |

*Calibrated offline reference profiles (`sim-prior-heavy`, `sim-high-res`) remain available for zero-cost multi-seed sweeps and CI testing, and are always explicitly marked `is_simulated=True`.*

---

## Core Modules (Experiments 1–5 + Evidence Engine)

1. **Experiment 1 — Ground-Truth Validity & Diversity** ([topology.py](src/blindspot_hunter/generators/topology.py), [charts.py](src/blindspot_hunter/generators/charts.py), [validator.py](src/blindspot_hunter/validator.py)): Deterministic `shapely` polygons & non-OCR charts (`ocr_labels_omitted=True`), WCAG 2.1 contrast (`>= 3.0`), sub-pixel legibility floors, SHA-256 uniqueness, and perceptual pixel-diff near-duplicate rejection.
2. **Experiment 2 — Counterfactual Causal Reliability** ([interventions.py](src/blindspot_hunter/interventions.py), [metrics.py](src/blindspot_hunter/metrics.py), [models.py](src/blindspot_hunter/models.py), [cache.py](src/blindspot_hunter/cache.py)): Separates `TCS` (`A & B`) from full `CPR` (`A & B & C`), computes `IS`, `NI`, `Prior Bias Rate`, 95% Wilson Score CIs, and failure taxonomy with SQLite caching and exponential `429`/`5xx` backoff.
3. **Visual Evidence Verification & Self-Reported Confidence** ([evidence.py](src/blindspot_hunter/evidence.py)): Validates model-cited bounding boxes and points against exact deterministic Shapely/Matplotlib feature regions (`EVS`, `EAS`, full-image cheat rejection `<=72%`, and **Demo C** detection), alongside `self_reported_confidence`, abstention coverage, selective risk, Brier Score, and 5-bin ECE.
4. **Experiment 3 — Adaptive Failure-Boundary Discovery** ([adaptive_search.py](src/blindspot_hunter/adaptive_search.py)): 1D monotonic binary search (empirical endpoint check) + 2D Gaussian Process Straddle (`Matern(nu=2.5) + WhiteKernel`) benchmarked against Fixed Grid and Random Sampling using **AU-BEQC** across multiple seeds.
5. **Experiment 4 — Real-World 15-Chart CC-BY Pilot** ([pilot.py](src/blindspot_hunter/pilot.py), [data/real_pilot/manifest.json](data/real_pilot/manifest.json)): 15 *Our World in Data* charts (`CC-BY 4.0`) paired with official downloaded CSV verification tables (`data/real_pilot/csv/`).
6. **Experiment 5 — Held-Out Generalization** ([adaptive_search.py](src/blindspot_hunter/adaptive_search.py)): Evaluates GP boundary Calibration MAE, Brier Score, and Failure-Region Classification Accuracy on unseen parameters.

Detailed methodology, upgrade roadmap traceability (completed vs. Phase 2 items), and engineering logs are in [TECHNICAL_REPORT.md](TECHNICAL_REPORT.md) and [VALIDATION_EVIDENCE.md](VALIDATION_EVIDENCE.md).

---

## Quickstart

### 1. Environment & Installation

```bash
cp .env.example .env   # Add GEMINI_API_KEY / OPENAI_API_KEY / OPENROUTER_API_KEY (optional for offline sim)

uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -e ".[dev]"
cd frontend && npm install && cd ..
```

### 2. Launch the Interactive Dashboard (React + FastAPI)

```bash
# Terminal 1 — FastAPI backend (Swagger docs at http://127.0.0.1:8000/docs)
export GEMINI_API_KEY="your-key"
.venv/bin/uvicorn blindspot_hunter.api:app --host 127.0.0.1 --port 8000

# Terminal 2 — React dashboard (http://localhost:5173)
cd frontend && npm run dev -- --port 5173
```

Alternatively, launch the **Streamlit 5-Tab Live Lab** or inspect the static HTML Atlas directly:

```bash
.venv/bin/streamlit run app_streamlit.py
open outputs/atlas/robustness_atlas.html
```

### 3. CLI Pipeline & Docker

```bash
# Generate & validate causal families (Exp 1)
PYTHONPATH=src .venv/bin/python -m blindspot_hunter.cli generate --families-per-subtask 4

# Run Visual Evidence Verification & Self-Reported Confidence benchmark
PYTHONPATH=src .venv/bin/python -m blindspot_hunter.cli evidence --families-per-subtask 1 --models gemini-3.5-flash-lite gemini-3.1-flash-lite

# Run Real-World 15-Chart CC-BY Pilot (Exp 4)
PYTHONPATH=src .venv/bin/python -m blindspot_hunter.cli pilot --models gemini-3.5-flash-lite gemini-3.1-flash-lite

# Run full Experiments 1-5 on live Gemini models (quota-friendly preset)
PYTHONPATH=src .venv/bin/python -m blindspot_hunter.cli run-all --live-budget --models gemini-3.5-flash-lite gemini-3.1-flash-lite

# Run offline calibrated reference sweep (zero API cost)
PYTHONPATH=src .venv/bin/python -m blindspot_hunter.cli run-all --models sim-prior-heavy sim-high-res

# Docker (headless CLI / pipeline execution)
docker build -t blindspot-hunter .
docker run --rm --env-file .env blindspot-hunter
```

### 4. Automated Verification

```bash
PYTHONPATH=src .venv/bin/pytest -v
cd frontend && npm run build
```

---

## Project Structure

```text
blindspot-hunter/
├── .github/workflows/ci.yml      # GitHub Actions (pytest + frontend build)
├── src/blindspot_hunter/
│   ├── generators/               # Deterministic Shapely topology & Matplotlib charts
│   ├── interventions.py          # (A, B, C) causal triplet builder
│   ├── validator.py              # Contrast, >=2px legibility, invariant, SHA-256 & perceptual diff checks
│   ├── evidence.py               # Visual Evidence Verification (EVS/EAS, Demo C) & Confidence Calibration (ECE)
│   ├── models.py / cache.py      # Gemini/OpenAI/OpenRouter REST clients + SQLite cache
│   ├── metrics.py                # TCS, CPR, IS, NI, Prior Bias, Wilson CI, taxonomy
│   ├── adaptive_search.py        # 1D monotonic bisection & 2D GP Straddle + Exp 5 held-out
│   ├── pilot.py                  # Exp 4: 15-chart CC-BY real-world transfer runner
│   ├── atlas.py                  # Standalone HTML Atlas & Matplotlib plot generator
│   ├── api.py                    # FastAPI REST endpoints for live dashboard
│   └── cli.py                    # Unified CLI entrypoint (`blindspot`)
├── frontend/                     # React 19 + TypeScript + Tailwind v4 dashboard
├── app_streamlit.py              # Standalone 5-tab Streamlit explorer
├── data/real_pilot/              # 15 CC-BY OWID PNG charts + verified CSV data
├── outputs/                      # Pre-generated live Experiment 1-5 JSONs, PNGs & HTML Atlas
├── docs/diagrams/                # System architecture & closed-loop process flow diagrams
├── docs/screenshots/             # Live React dashboard & evidence overlay screenshots
├── tests/                        # 19 unit & integration tests (backend, evidence, API, Streamlit)
├── TECHNICAL_REPORT.md           # Design choices, variation strategy & measured findings
├── VALIDATION_EVIDENCE.md        # Validator rejection logs, live failures & engineering fixes
└── LICENSE                       # MIT License
```

---

## License & Limitations

- **Code License:** [MIT License](LICENSE). **Pilot Chart Data:** 15 *Our World in Data* visualizations under `CC-BY 4.0` ([data/real_pilot/manifest.json](data/real_pilot/manifest.json)).
- **Scope Limitations:** Metrics capture observable black-box VLM responses rather than internal model representations. The 15-chart pilot is an exploratory transfer study, and live measurements are strictly separated from calibrated `sim-*` profiles across all outputs.
