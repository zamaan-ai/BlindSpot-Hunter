# BlindSpot Hunter — Technical Report

**Track:** Track 2 — Visual Task Factory (Visual Problem & Model Evaluation)  
**Event:** Innodata AI Hackathon 2026  
**System:** Causal Perception Forensics & Adaptive Failure Boundary Discovery

---

## 1. Design Decisions & Core Assumptions

### 1.1 Why Causal Triplets Instead of Single-Image Accuracy
Standard visual benchmarks (e.g., MMMU, ChartQA, BlindTest) evaluate isolated `(image, question, answer)` tuples. High aggregate scores conceal two failure modes:
1. **Language-prior hallucinations:** A VLM answers correctly when the visual pattern matches common priors, yet fails to flip its answer when the decisive visual evidence changes.
2. **Nuisance brittleness:** A VLM changes its answer when irrelevant visual attributes (background tint, gridline style, legend location, corner markers) change while semantics remain invariant.

**Design Decision:** BlindSpot Hunter generates **3-way causal intervention families** `(A: Baseline, B: Meaningful Intervention, C: Nuisance Intervention)` sharing a deterministic seed:
- **TCS (Twin Consistency Score)** measures 2-condition counterfactual sensitivity: $\mathbf{1}[\hat{Y}_A = Y_A]\cdot\mathbf{1}[\hat{Y}_B = Y_B]$.
- **CPR (Causal Perception Reliability)** strictly measures full 3-condition causal consistency: $\mathbf{1}[\hat{Y}_A = Y_A]\cdot\mathbf{1}[\hat{Y}_B = Y_B]\cdot\mathbf{1}[\hat{Y}_C = Y_C]$.
- **IS (Intervention Sensitivity)** = accuracy on Meaningful Condition B.
- **NI (Nuisance Invariance)** = accuracy on Nuisance Condition C.
- **Prior Bias Rate** = fraction of families where Baseline A passes while Meaningful B fails.

### 1.2 Zero-LLM Ground Truth & Anti-OCR Shortcut Policy
- **Assumption:** Ground truth must never be generated or verified by the evaluated VLM.
- **Domain A (Visual Topology):** Implemented in [topology.py](src/blindspot_hunter/generators/topology.py). Geometry (`LineString`, `Point`, `Polygon`, `unary_union`) is computed via `shapely`, and rendered pixels are drawn directly from the exact Shapely buffer polygons (`draw.polygon`) so visual boundaries match mathematical connectivity.
- **Domain B (Chart Understanding):** Implemented in [charts.py](src/blindspot_hunter/generators/charts.py). Direct bar-top numeric labels are explicitly omitted (`ocr_labels_omitted=True`) so VLMs cannot bypass visual bar-height, legend-color, or Y-axis scale reading via OCR shortcuts.

### 1.3 Adaptive Failure-Boundary Discovery
In [adaptive_search.py](src/blindspot_hunter/adaptive_search.py):
- **1D Monotonic Binary Search** verifies endpoint monotonicity (`acc_hi >= acc_lo`) before bisecting a single perceptual threshold (e.g., `gap_px` at fixed `distractor_count = 2`).
- **2D Gaussian Process Straddle Search** uses a `Matern(nu=2.5) + WhiteKernel` surrogate over normalized $\theta \in [0, 1]^2$ and selects points maximizing $\alpha(\theta) = 1.96\,\sigma(\theta) - |\mu(\theta) - \tau|$ near reliability threshold $\tau = 0.80$, compared against Fixed Grid and Random sampling via **AU-BEQC** (Area Under Boundary-Error-vs-Query Curve) across multiple random seeds (`[42, 43]`).
- **Experiment 5 (Held-Out Generalization)** evaluates the fitted GP boundary on unseen parameter configurations (`n_heldout = 8`), reporting Calibration MAE, Brier Score, and Failure-Region Classification Accuracy.

---

## 2. Task Variation Strategy

| Domain | Subtask | Meaningful Intervention (`B`) | Nuisance Intervention (`C`) | Controlled Variation Parameters |
| :--- | :--- | :--- | :--- | :--- |
| **Topology** | `gap_vs_connected` | Opens/closes bridge gap between A & B | Background tint, gridlines, corner badge | `gap_px`, `stroke_px`, `distractor_count`, `offset_y` |
| **Topology** | `intersection_vs_nearmiss` | Switches crossing vs `clearance_px` near-miss | Background tint, gridlines, corner badge | `clearance_px`, `phase`, `amp1`, `distractor_count` |
| **Topology** | `enclosure_check` | Opens/closes `gap_deg` arc around dot X | Background tint, gridlines, corner badge | `gap_deg`, `n_sides`, `gap_angle_deg`, `dot_dx/dy` |
| **Charts** | `legend_swap` | Permutes legend-to-color series mapping | Background tint, grid dash, legend location | `target_cat`, `bar_gap_delta`, `clutter_level`, `winner_idx` |
| **Charts** | `truncated_axis` | Flips true ratio (`>= 2.0x` vs `< 1.3x`) | Background tint, bar palette, title phrasing | `y_min`, `val_a`, `val_b`, `is_double_or_more` |
| **Charts** | `close_bars` | Swaps tallest and runner-up region bars | Background tint, bar color | `delta`, `clutter_level`, `winner_idx`, `runner_up_idx` |

---

## 3. Evaluated Models, Core Stack & Datasets

### 3.1 Evaluated Live Models (Google Gemini REST API, `API errors: 0`)
- **`gemini-3.5-flash-lite`** (`temperature=0.0`, `maxOutputTokens=512`, `BLINDSPOT_CONCURRENCY=1`, `0.8s` pacing)
- **`gemini-3.1-flash-lite`** (`temperature=0.0`, `maxOutputTokens=512`, `BLINDSPOT_CONCURRENCY=1`, `0.8s` pacing)

*(Calibrated offline profiles `sim-prior-heavy` and `sim-high-res` are strictly labeled `is_simulated=True` for unit tests and zero-cost CI reproducibility, and are never mixed with live API metrics.)*

### 3.2 Core Stack & Datasets
- **Python Backend:** `shapely>=2.0`, `matplotlib>=3.8`, `pillow>=10.0`, `scikit-learn>=1.4`, `numpy>=1.26`, `scipy>=1.11`, `pydantic>=2.6`, `httpx>=0.27`, `fastapi`, `uvicorn`, `streamlit>=1.32`, `pytest>=8.0`.
- **Frontend:** React 19, Vite 6, TypeScript, Tailwind CSS v4, Three.js, Vanta.js, GSAP, `motion`, `lucide-react`, and `react-icons`.
- **Real-World Pilot Dataset (Exp 4):** 15 open-access charts from **Our World in Data** (`CC-BY 4.0`) stored in [data/real_pilot/manifest.json](data/real_pilot/manifest.json), with ground truth cross-verified against official OWID CSV downloads (`data/real_pilot/csv/`).

---

## 4. Measured Experimental Summary (`23` Families / `69` Tasks / `2` Seeds)

1. **Experiment 1 (Validity & Diversity):** Generated `27` candidate families $\rightarrow$ accepted `23` (`69` tasks, acceptance rate `85.19%`), rejected `4` invalid candidates, `100%` unique SHA-256 images (`69/69`).
2. **Experiment 2 (Causal Forensics, `138` live predictions, `0` API errors):**
   - `gemini-3.5-flash-lite`: Baseline `100.0%`, `IS=100.0%`, `NI=100.0%`, `TCS=100.0%`, `CPR=100.0%` (`95% CI [85.7%, 100.0%]`) across the 23 visually distinct `(A, B, C)` triplets.
   - `gemini-3.1-flash-lite`: Baseline `95.7%`, `IS=95.7%`, `NI=95.7%`, `TCS=91.3%`, `CPR=91.3%` (`95% CI [73.2%, 97.6%]`), Charts `CPR=83.3%` (`95% CI [55.2%, 95.3%]`), Prior Bias `8.3%` on Charts (`chart_truncated_axis_001` & `chart_truncated_axis_002`).
3. **Experiment 3 & 5 (Adaptive Boundary & Held-Out Generalization, `seeds=[42, 43]`):**
   - **1D Monotonic Binary Search (`topology/gap_vs_connected`):** Both models verified monotonicity in 8 queries, isolating `3.49 px` (`gemini-3.5-flash-lite`) and `3.33 px` (`gemini-3.1-flash-lite`).
   - **2D `topology/gap_vs_connected` (`gap_px ∈ [2.0, 12.0]`):** `gemini-3.5-flash-lite` Adaptive `0.220 ± 0.000` vs Grid `0.173`; `gemini-3.1-flash-lite` Adaptive `0.183 ± 0.003` vs Grid `0.173`; Held-out failure-region accuracy `75%` for both (`MAE = 0.167` / `0.101`).
   - **2D `charts/close_bars` (`delta ∈ [1.2, 10.0]`):** Both live models scored `100%` across the grid (`AU-BEQC=0.000`, Held-out `100%`, `MAE=0.0001`).
4. **Experiment 4 (15-Chart CC-BY Real-World Pilot):**
   - `gemini-3.1-flash-lite`: `15/15` (`100.0%`, `95% CI [79.6%, 100.0%]`).
   - `gemini-3.5-flash-lite`: `14/15` (`93.3%`, `95% CI [70.2%, 98.8%]`), failing `real_09` (*Urban and rural population, India*: predicted `Yes` for $\ge 2\times$ when verified ratio is `1.80x`).
5. **Visual Evidence Verification & Self-Reported Confidence Calibration (`6` Families / `18` Tasks per model, [outputs/evidence_calibration.json](outputs/evidence_calibration.json)):**
   - `gemini-3.5-flash-lite`: Answer `100.0%`, **`EVS = 94.4%`** (`95% CI [74.2%, 99.0%]`), **`EAS = 94.4%`**, **Demo C (`Right Answer, Wrong Evidence`) = `1/18` (`5.6%`)**, `self_reported_confidence` `ECE = 0.000`, `Brier = 0.000` (`17` grounded, `1` ungrounded guess).
   - `gemini-3.1-flash-lite`: Answer `94.4%` (`CI [74.2%, 99.0%]`), yet **`EVS = 61.1%`** (`CI [38.6%, 79.7%]`) and **`EAS = 55.6%`** (`CI [33.7%, 75.4%]`), exposing **`7/18` (`38.9%`)** Demo C / localization misses (`10` grounded, `1` reasoning failure on `truncated_axis`, `1` nuisance drift, `6` ungrounded guesses) with `self_reported_confidence` `ECE = 0.0556`, `Brier = 0.0556`.

---

## 5. Upgrade Roadmap Traceability (Suggested vs. Completed)

| Priority | Roadmap Recommendation | Status | Implementation & Verification Notes |
| :---: | :--- | :---: | :--- |
| **P0** | **Visual Evidence Verification Engine** (`EVS`, `EAS`, `Demo C`, overlays) | **Done** | Implemented in [evidence.py](src/blindspot_hunter/evidence.py), deterministic `evidence_region` in [topology.py](src/blindspot_hunter/generators/topology.py) & [charts.py](src/blindspot_hunter/generators/charts.py), `POST /api/eval-evidence`, SVG overlays in React Studio, trivial box rejection (`>72%`), and live Gemini benchmark (`38.9%` Demo C caught on `3.1`). |
| **P1** | **Confidence Calibration & Abstention** (`ECE`, `Brier`, `Coverage`, `Selective Risk`) | **Done** | Integrated into structured probe schema with explicit `self_reported_confidence` labeling, `ABSTAIN` support, 5-bin `ECE`, `Brier Score`, `Coverage`, and `Selective Risk`. |
| **P0/P1** | **4-Way Failure Separation** (`Perception` vs `Reasoning` vs `Nuisance` vs `Instruction`) | **Done** | Implemented `classify_diagnostic_mechanism` cross-analyzing answer correctness, `EVS`, Nuisance C, and format parsing across records & UI. |
| **Support** | **Post-Render Pixel & Near-Duplicate Validation** | **Done** | Added independent PNG feature crop variance (`rendered_feature_visible`), whole-image perceptual diff (`>= 8px`), and decisive-region edit verification (`>= 6px`) in [validator.py](src/blindspot_hunter/validator.py). |
| **P1** | **Adaptive Search Safeguards** (multi-threshold evidence/confidence boundaries) | **Partial** | Matched query budgets, multi-seed AU-BEQC (`[42, 43]`), empirical monotonicity checks, and held-out Exp 5 are live; generalizing 2D GP Straddle to `EVS`/confidence boundaries is queued for Phase 2. |
| **P1** | **Expanded Real-World Chart Benchmark** (`n >> 15`) | **Planned** | Current 15 CSV-verified OWID `CC-BY 4.0` charts remain an exploratory pilot; scaling to matched multi-domain real datasets is scheduled for Phase 2. |
| **P2** | **Model-Version Regression Suite & Human-Perception Study** | **Planned** | Prompts, seeds, model IDs, and Wilson 95% CIs are logged per run; automated regression diffing across provider versions and multi-scale human legibility trials are deferred to Phase 2. |

---

## 6. Limitations & Honest Disclosure

- Metrics measure observable VLM output behavior only and do not infer internal model weights or mechanisms.
- With `n_trials_per_point = 1` in `--live-budget` mode, single-query Bernoulli variance on `topology/gap_vs_connected` caused 2D GP Straddle (`0.183–0.220`) to trail fixed Grid (`0.173`) slightly, whereas on multi-trial runs and calibrated simulator benchmarks (`0.111–0.133` vs `0.169–0.173`) Straddle outperformed Grid cleanly.
- `charts/close_bars` saturated at `100%` on Gemini 3.x models even down to `delta = 1.2`, indicating these models handle clean bar height differences well while remaining vulnerable to `truncated_axis` and `enclosure` nuisance perturbations.
- The 15-chart OWID pilot is an exploratory transfer study, not a universal real-world benchmark.
