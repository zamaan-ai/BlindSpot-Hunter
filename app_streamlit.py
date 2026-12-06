"""Interactive 5-Tab Live Lab for BlindSpot Hunter (Perceptual Robustness Atlas)."""

from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from blindspot_hunter.adaptive_search import run_1d_monotonic_binary_search
from blindspot_hunter.cache import ResponseCache
from blindspot_hunter.interventions import (
    CHART_SUBTASKS,
    TOPOLOGY_SUBTASKS,
    build_chart_family,
    build_topology_family,
)
from blindspot_hunter.models import build_vlm_client, evaluate_task_with_cache, normalize_choice_answer
from blindspot_hunter.pilot import PilotManifest
from blindspot_hunter.schemas import ConditionRole, Domain, TaskSpec
from blindspot_hunter.validator import validate_task

st.set_page_config(
    page_title="BlindSpot Hunter — Live Perception Forensics Lab",
    page_icon="🎯",
    layout="wide",
)

OUT_DIR = Path("outputs")
PILOT_MANIFEST_PATH = Path("data/real_pilot/manifest.json")
LIVE_SANDBOX_DIR = OUT_DIR / "live_sandbox"
CACHE_PATH = OUT_DIR / "vlm_cache.sqlite"


def _get_cache() -> ResponseCache:
    return ResponseCache(CACHE_PATH)


def _resolve_client(model_choice: str, api_key_override: str):
    if api_key_override.strip():
        if model_choice.startswith("gemini"):
            os.environ["GEMINI_API_KEY"] = api_key_override.strip()
        else:
            os.environ["OPENAI_API_KEY"] = api_key_override.strip()
    return build_vlm_client(model_choice)


st.title("BlindSpot Hunter — Live Causal Perception Forensics Lab")
st.caption(
    "Programmatic Causal Triplets (Baseline A · Meaningful B · Nuisance C) · "
    "Independent Shapely/Matplotlib Validation · GP Straddle Boundary Discovery · 15-Chart CC-BY Pilot"
)

# ---------------- Sidebar: Live Model & API Controls ----------------
with st.sidebar:
    st.header("Live Evaluation Controls")
    preset_models = [
        "gemini-3.5-flash-lite",
        "gemini-3.1-flash-lite",
        "sim-prior-heavy",
        "sim-high-res",
        "Custom Model ID...",
    ]
    selected_preset = st.selectbox("Target VLM", preset_models, index=0)
    if selected_preset == "Custom Model ID...":
        active_model = st.text_input("Enter Model ID", value="gemini-3.5-flash-lite")
    else:
        active_model = selected_preset

    api_key_input = st.text_input(
        "API Key (optional if exported in env)",
        type="password",
        help="Used for live Gemini or OpenAI-compatible VLM calls inside Tabs 2, 3 & 5.",
    )
    key_present = bool(
        api_key_input.strip()
        or os.environ.get("GEMINI_API_KEY")
        or os.environ.get("OPENAI_API_KEY")
        or os.environ.get("OPENROUTER_API_KEY")
        or os.environ.get("GROQ_API_KEY")
    )
    if active_model.startswith("sim-"):
        st.info("Offline calibrated simulator profile active (zero API cost).")
    elif key_present:
        st.success("Live API key detected.")
    else:
        st.warning("No live API key in env/input — paste one above or switch to `sim-*` to test live buttons.")

    st.divider()
    st.markdown("**Artifacts**")
    if (OUT_DIR / "atlas" / "robustness_atlas.html").exists():
        st.caption("`outputs/atlas/robustness_atlas.html` ready")
    if CACHE_PATH.exists():
        st.caption(f"SQLite cache active (`{CACHE_PATH.stat().st_size // 1024} KB`)")

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    [
        "1. Atlas Overview (Exp 1–5)",
        "2. Live Causal Triplet Studio",
        "3. Adaptive Boundary & 1D Hunt",
        "4. Real-World 15-Chart Pilot",
        "5. Custom Image Probe",
    ]
)

# ---------------- TAB 1: Atlas Overview ----------------
with tab1:
    manifest_path = OUT_DIR / "dataset_manifest.json"
    eval_path = OUT_DIR / "causal_eval_results.json"
    if not manifest_path.exists() or not eval_path.exists():
        st.warning("No pre-computed `outputs/` found yet. Run `blindspot run-all` or use Tab 2 live!")
    else:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        eval_data = json.loads(eval_path.read_text(encoding="utf-8"))

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Accepted Causal Families", manifest["accepted_count"])
        c2.metric("Unique Image Ratio", f"{manifest['diversity_audit']['unique_image_ratio']*100:.0f}%")
        c3.metric("Validator Rejections (Exp 1)", len(manifest["rejected_candidates"]))
        c4.metric("Acceptance Rate", f"{manifest['acceptance_rate']*100:.1f}%")

        st.subheader("Experiment 2: Causal Reliability Metrics (TCS = A&B | CPR = A&B&C)")
        df_sum = pd.DataFrame(eval_data["summaries"])
        scope_filter = st.multiselect(
            "Filter Scopes",
            options=sorted(df_sum["scope"].unique().tolist()),
            default=[s for s in ["overall", "topology", "charts"] if s in df_sum["scope"].unique()],
        )
        st.dataframe(df_sum[df_sum["scope"].isin(scope_filter)], width="stretch")

        col_a, col_b = st.columns(2)
        causal_png = OUT_DIR / "atlas" / "causal_metrics_comparison.png"
        tax_png = OUT_DIR / "atlas" / "failure_taxonomy.png"
        if causal_png.exists():
            col_a.image(str(causal_png), caption="Causal Sensitivity, Invariance, TCS & CPR")
        if tax_png.exists():
            col_b.image(str(tax_png), caption="Observable Failure Fingerprint Taxonomy")

        with st.expander("Experiment 1: Validator Rejection Audit & Diversity Breakdown"):
            st.json(manifest["diversity_audit"])
            st.write("**Rejected Candidates:**")
            for rc in manifest["rejected_candidates"]:
                st.error(f"`{rc['family_id']}` — {'; '.join(rc['notes'])}")

        st.subheader("Saved Causal Triplet Browser")
        families = manifest["families"]
        fam_ids = [f["family_id"] for f in families]
        sel_id = st.selectbox("Inspect Saved Family", fam_ids)
        fam = next(f for f in families if f["family_id"] == sel_id)
        st.write("**Question:**", fam["baseline"]["question"])

        p1, p2, p3 = st.columns(3)
        p1.image(fam["baseline"]["image_path"], caption=f"Baseline (A) | GT: {fam['baseline']['ground_truth']}")
        p2.image(fam["meaningful"]["image_path"], caption=f"Meaningful (B) | GT: {fam['meaningful']['ground_truth']}")
        p3.image(fam["nuisance"]["image_path"], caption=f"Nuisance (C) | GT: {fam['nuisance']['ground_truth']}")

        preds = [p for p in eval_data["predictions"] if p["family_id"] == sel_id]
        if preds:
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "model_id": p["model_id"],
                            "condition": p["condition"],
                            "ground_truth": p["ground_truth"],
                            "parsed_answer": p["parsed_answer"],
                            "is_correct": p["is_correct"],
                            "raw_response": p["raw_response"],
                        }
                        for p in preds
                    ]
                ),
                width="stretch",
            )

# ---------------- TAB 2: Live Causal Triplet Studio ----------------
with tab2:
    st.subheader("Live Causal Triplet Generator, Independent Validator & VLM Probe")
    st.markdown(
        "Adjust parameters in real time (even below legibility limits to watch the **Validator reject invalid tasks**), "
        "then query your selected VLM directly."
    )

    col_cfg1, col_cfg2, col_cfg3 = st.columns(3)
    live_domain = col_cfg1.selectbox("Domain", [Domain.TOPOLOGY.value, Domain.CHARTS.value])
    sub_opts = TOPOLOGY_SUBTASKS if live_domain == Domain.TOPOLOGY.value else CHART_SUBTASKS
    live_subtask = col_cfg2.selectbox("Subtask", sub_opts)
    live_seed = int(col_cfg3.number_input("Seed", min_value=1, max_value=99999, value=101, step=1))

    override_params: dict = {}
    p_cols = st.columns(3)
    if live_subtask == "gap_vs_connected":
        base_conn = p_cols[0].checkbox("Baseline Connected?", value=False)
        gap_px = p_cols[1].slider("Gap Size (px) [<2px triggers Validator Reject!]", 0.4, 24.0, 6.0, 0.2)
        dist_cnt = p_cols[2].slider("Distractor Lines", 0, 6, 2, 1)
        override_params = {"connected": base_conn, "gap_px": gap_px, "distractor_count": dist_cnt}
    elif live_subtask == "intersection_vs_nearmiss":
        base_int = p_cols[0].checkbox("Baseline Intersects?", value=False)
        clr_px = p_cols[1].slider("Clearance (px) [<2px triggers Validator Reject!]", 0.4, 22.0, 5.0, 0.2)
        dist_cnt = p_cols[2].slider("Distractor Lines", 0, 5, 2, 1)
        override_params = {"intersect": base_int, "clearance_px": clr_px, "distractor_count": dist_cnt}
    elif live_subtask == "enclosure_check":
        base_cls = p_cols[0].checkbox("Baseline Closed?", value=False)
        gap_deg = p_cols[1].slider("Opening Angle (deg)", 2.0, 45.0, 20.0, 1.0)
        n_sides = p_cols[2].slider("Polygon Sides", 12, 32, 22, 2)
        override_params = {"closed": base_cls, "gap_deg": gap_deg, "n_sides": n_sides}
    elif live_subtask == "legend_swap":
        gap_d = p_cols[0].slider("Bar Gap Delta [<3.0 triggers Validator Reject!]", 1.0, 24.0, 8.0, 0.5)
        clutter = p_cols[1].slider("Visual Clutter", 0.0, 0.9, 0.4, 0.05)
        qtr = p_cols[2].selectbox("Target Quarter", ["Q1", "Q2", "Q3", "Q4"], index=2)
        override_params = {"bar_gap_delta": gap_d, "clutter_level": clutter, "target_cat": qtr}
    elif live_subtask == "truncated_axis":
        dbl = p_cols[0].checkbox("Baseline >= 2x Ratio?", value=False)
        ymin = p_cols[1].slider("Y-Axis Minimum (Truncation)", 0.0, 78.0, 72.0, 2.0)
        override_params = {"is_double_or_more": dbl, "y_min": ymin}
    elif live_subtask == "close_bars":
        delta = p_cols[0].slider("Top-2 Bar Delta [<2.5 triggers Validator Reject!]", 0.5, 22.0, 5.0, 0.5)
        clutter = p_cols[1].slider("Grid Clutter", 0.0, 0.9, 0.4, 0.05)
        override_params = {"delta": delta, "clutter_level": clutter}

    if live_domain == Domain.TOPOLOGY.value:
        live_fam = build_topology_family(0, live_subtask, live_seed, LIVE_SANDBOX_DIR, override_params=override_params)
    else:
        live_fam = build_chart_family(0, live_subtask, live_seed, LIVE_SANDBOX_DIR, override_params=override_params)

    if live_fam.intervention_valid:
        st.success("Independent Validator (Module 3): PASSED all legibility, contrast, and causal invariants.")
    else:
        st.error(f"Independent Validator (Module 3): REJECTED — {'; '.join(live_fam.validation_notes)}")

    st.write("**Prompt:**", live_fam.baseline.question)
    lc1, lc2, lc3 = st.columns(3)
    lc1.image(live_fam.baseline.image_path, caption=f"Baseline (A) | GT: {live_fam.baseline.ground_truth}")
    lc2.image(live_fam.meaningful.image_path, caption=f"Meaningful (B) | GT: {live_fam.meaningful.ground_truth}")
    lc3.image(live_fam.nuisance.image_path, caption=f"Nuisance (C) | GT: {live_fam.nuisance.ground_truth}")

    with st.expander("Validator Telemetry & Ground-Truth Metadata"):
        st.json(
            {
                "baseline_checks": validate_task(live_fam.baseline).model_dump(),
                "meaningful_checks": validate_task(live_fam.meaningful).model_dump(),
                "nuisance_checks": validate_task(live_fam.nuisance).model_dump(),
            }
        )

    if st.button(f"Query `{active_model}` on This Live Triplet (A, B, C)", type="primary"):
        try:
            client = _resolve_client(active_model, api_key_input)
            cache = _get_cache()
            with st.spinner(f"Querying {active_model} on A, B, C..."):
                pa = evaluate_task_with_cache(client, live_fam.baseline, cache=cache)
                pb = evaluate_task_with_cache(client, live_fam.meaningful, cache=cache)
                pc = evaluate_task_with_cache(client, live_fam.nuisance, cache=cache)

            tcs = pa.is_correct and pb.is_correct
            cpr = tcs and pc.is_correct
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Baseline (A)", f"{pa.parsed_answer} ({'OK' if pa.is_correct else 'FAIL'})")
            m2.metric("Meaningful (B)", f"{pb.parsed_answer} ({'OK' if pb.is_correct else 'FAIL'})")
            m3.metric("Nuisance (C)", f"{pc.parsed_answer} ({'OK' if pc.is_correct else 'FAIL'})")
            m4.metric("TCS / CPR", f"{'PASS' if tcs else 'FAIL'} / {'PASS' if cpr else 'FAIL'}")

            if pa.is_correct and not pb.is_correct:
                st.warning("Prior Bias Detected: Model answered Baseline A correctly but failed Meaningful intervention B.")
            if pa.is_correct and not pc.is_correct:
                st.warning("Nuisance Sensitivity Detected: Irrelevant visual change C broke the model's answer.")
            st.dataframe(pd.DataFrame([pa.model_dump(), pb.model_dump(), pc.model_dump()]), width="stretch")
        except Exception as exc:  # noqa: BLE001
            st.error(f"Live evaluation failed: {exc}")

# ---------------- TAB 3: Adaptive Boundary & 1D Hunt ----------------
with tab3:
    st.subheader("Experiment 3 & 5: Adaptive Failure-Boundary Discovery & Held-Out Generalization")
    b_path = OUT_DIR / "boundary_experiments.json"
    ho_path = OUT_DIR / "heldout_generalization.json"
    if b_path.exists():
        b_data = json.loads(b_path.read_text(encoding="utf-8"))
        st.write("**Multi-Seed AU-BEQC Summary (Lower is Better)**")
        st.dataframe(pd.DataFrame(b_data["multi_seed_summaries"]), width="stretch")
        for i, exp in enumerate(b_data["primary_runs"]):
            st.markdown(f"**{exp['model_id']} ({exp['domain']}/{exp['subtask']})** — {exp['discovered_cliff_summary']}")
            img = OUT_DIR / "atlas" / f"adaptive_boundary_{i}.png"
            if img.exists():
                st.image(str(img))
    if ho_path.exists():
        st.write("**Experiment 5: Held-Out Generalization**")
        ho_data = json.loads(ho_path.read_text(encoding="utf-8"))
        st.dataframe(pd.DataFrame([{k: v for k, v in r.items() if k != "records"} for r in ho_data]), width="stretch")

    st.divider()
    st.subheader("Live 1D Monotonic Breaking-Point Probe")
    h_col1, h_col2, h_col3 = st.columns(3)
    h_dom = h_col1.selectbox("Hunt Domain", ["topology", "charts"])
    h_sub = "gap_vs_connected" if h_dom == "topology" else "close_bars"
    h_tau = h_col2.slider("Reliability Threshold τ", 0.5, 0.95, 0.80, 0.05)
    h_steps = h_col3.slider("Binary Search Steps", 3, 7, 5, 1)

    if st.button(f"Run Live 1D Breaking-Point Hunt on `{active_model}`"):
        try:
            client = _resolve_client(active_model, api_key_input)
            cache = _get_cache()
            with st.spinner("Running monotonic check + binary search..."):
                res = run_1d_monotonic_binary_search(
                    client=client,
                    output_dir=LIVE_SANDBOX_DIR,
                    domain=h_dom,
                    subtask=h_sub,
                    fixed_param1=2.0 if h_dom == "topology" else 0.3,
                    tau=h_tau,
                    max_steps=h_steps,
                    n_trials_per_point=1,
                    cache=cache,
                )
            st.json(res)
            df_trace = pd.DataFrame(res["trace"]).sort_values("param0")
            fig, ax = plt.subplots(figsize=(7.5, 3.2), dpi=120)
            ax.plot(df_trace["param0"], df_trace["accuracy"], "o-", color="#2563EB", linewidth=2)
            ax.axhline(h_tau, color="#DC2626", linestyle="--", label=f"τ={h_tau:.2f}")
            ax.set_xlabel("gap_px" if h_dom == "topology" else "bar delta")
            ax.set_ylabel("Observed Accuracy")
            ax.set_ylim(-0.05, 1.1)
            ax.legend()
            st.pyplot(fig)
            plt.close(fig)
        except Exception as exc:  # noqa: BLE001
            st.error(f"Live hunt failed: {exc}")

# ---------------- TAB 4: Real-World 15-Chart Pilot ----------------
with tab4:
    st.subheader("Experiment 4: 15-Chart Open-Access Real-World Transfer Pilot (CC-BY 4.0)")
    p_path = OUT_DIR / "pilot_report.json"
    if PILOT_MANIFEST_PATH.exists():
        pilot_manifest = PilotManifest.model_validate_json(PILOT_MANIFEST_PATH.read_text(encoding="utf-8"))
        pilot_results = json.loads(p_path.read_text(encoding="utf-8")) if p_path.exists() else {}
        if pilot_results.get("model_summaries"):
            st.dataframe(pd.DataFrame(pilot_results["model_summaries"]), width="stretch")

        rows = pilot_results.get("results", [])
        f_col1, f_col2 = st.columns(2)
        avail_models = sorted({r["model_id"] for r in rows}) if rows else []
        f_model = f_col1.selectbox("Filter Results by Model", ["All"] + avail_models)
        f_status = f_col2.selectbox("Filter Outcome", ["All", "Failed Only", "Passed Only"])

        filtered_entries = []
        for entry in pilot_manifest.entries:
            matched_rows = [r for r in rows if r["chart_id"] == entry.chart_id]
            if f_model != "All":
                matched_rows = [r for r in matched_rows if r["model_id"] == f_model]
            if f_status == "Failed Only" and not any(not r["is_correct"] for r in matched_rows):
                continue
            if f_status == "Passed Only" and not any(r["is_correct"] for r in matched_rows):
                continue
            filtered_entries.append((entry, matched_rows))

        st.write(f"Showing **{len(filtered_entries)} / {len(pilot_manifest.entries)}** real-world charts:")
        for entry, matched_rows in filtered_entries:
            with st.container(border=True):
                c_img, c_info = st.columns([1.2, 1.8])
                if Path(entry.image_path).exists():
                    c_img.image(entry.image_path, width="stretch")
                c_info.markdown(f"### `{entry.chart_id}` — {entry.source_name}")
                c_info.markdown(f"**License:** `{entry.license}` | **Matched Synthetic Family:** `{entry.matched_synthetic_subtask}`")
                c_info.markdown(f"**Question:** {entry.question}")
                c_info.markdown(f"**Verified Ground Truth:** `{entry.ground_truth}` — *{entry.verification_note}*")
                c_info.markdown(f"[Official Source]({entry.source_url})")
                if matched_rows:
                    c_info.dataframe(
                        pd.DataFrame(
                            [
                                {
                                    "model_id": r["model_id"],
                                    "parsed_answer": r["parsed_answer"],
                                    "is_correct": r["is_correct"],
                                }
                                for r in matched_rows
                            ]
                        ),
                        width="stretch",
                    )
    else:
        st.info("`data/real_pilot/manifest.json` not found.")

# ---------------- TAB 5: Custom Image Probe ----------------
with tab5:
    st.subheader("Custom Image Live VLM Probe")
    st.markdown("Upload any PNG/JPG chart or topology diagram to test your selected VLM live.")
    uploaded = st.file_uploader("Upload PNG or JPG", type=["png", "jpg", "jpeg"])
    custom_q = st.text_area(
        "Question",
        value="Looking carefully at the chart/image, answer the question strictly using one of the choices.",
    )
    choices_raw = st.text_input("Allowed Choices (comma-separated)", value="Yes, No")
    expected_gt = st.text_input("Optional Expected Ground Truth (for scoring)", value="")

    if uploaded is not None:
        st.image(uploaded, width=520)
        if st.button(f"Run `{active_model}` on Uploaded Image", type="primary"):
            try:
                raw_bytes = uploaded.getvalue()
                with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tf:
                    tf.write(raw_bytes)
                    tmp_img_path = tf.name
                choices = [c.strip() for c in choices_raw.split(",") if c.strip()] or ["Yes", "No"]
                task = TaskSpec(
                    task_id="custom_probe",
                    family_id="custom_probe",
                    domain=Domain.CHARTS,
                    subtask="custom",
                    condition=ConditionRole.BASELINE,
                    seed=0,
                    params={},
                    question=custom_q,
                    answer_choices=choices,
                    ground_truth=expected_gt.strip() or choices[0],
                    image_path=tmp_img_path,
                    image_sha256=hashlib.sha256(raw_bytes).hexdigest(),
                )
                client = _resolve_client(active_model, api_key_input)
                raw = client.query_image(task, temperature=0.0)
                parsed = normalize_choice_answer(raw, choices)
                st.success(f"**Raw Response:** `{raw}` | **Parsed Choice:** `{parsed}`")
                if expected_gt.strip():
                    if parsed == expected_gt.strip():
                        st.info("Match: CORRECT against provided ground truth.")
                    else:
                        st.error(f"Mismatch: Expected `{expected_gt.strip()}`, got `{parsed}`.")
            except Exception as exc:  # noqa: BLE001
                st.error(f"Probe failed: {exc}")
