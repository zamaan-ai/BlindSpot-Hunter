"""FastAPI backend exposing BlindSpot Hunter Experiments 1-5 & Live Studio APIs."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from blindspot_hunter.adaptive_search import run_1d_monotonic_binary_search
from blindspot_hunter.cache import ResponseCache
from blindspot_hunter.evidence import evaluate_evidence_task, summarize_evidence_records
from blindspot_hunter.interventions import build_chart_family, build_topology_family
from blindspot_hunter.models import build_vlm_client, evaluate_task_with_cache, normalize_choice_answer
from blindspot_hunter.pilot import PilotManifest
from blindspot_hunter.schemas import ConditionRole, Domain, TaskSpec
from blindspot_hunter.validator import validate_task

OUT_DIR = Path("outputs")
DATA_DIR = Path("data")
LIVE_SANDBOX_DIR = OUT_DIR / "live_sandbox"
CACHE_PATH = OUT_DIR / "vlm_cache.sqlite"
PILOT_MANIFEST_PATH = DATA_DIR / "real_pilot" / "manifest.json"

app = FastAPI(title="BlindSpot Hunter API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

OUT_DIR.mkdir(parents=True, exist_ok=True)
LIVE_SANDBOX_DIR.mkdir(parents=True, exist_ok=True)
if DATA_DIR.exists():
    app.mount("/data", StaticFiles(directory=str(DATA_DIR)), name="data")
app.mount("/outputs", StaticFiles(directory=str(OUT_DIR)), name="outputs")


def _read_json(path: Path, default: Any) -> Any:
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def _resolve_client(model_id: str, api_key: str | None = None):
    if api_key and api_key.strip():
        if model_id.startswith("gemini"):
            os.environ["GEMINI_API_KEY"] = api_key.strip()
        else:
            os.environ["OPENAI_API_KEY"] = api_key.strip()
    return build_vlm_client(model_id)


class TripletRequest(BaseModel):
    domain: str
    subtask: str
    seed: int = 101
    params: dict[str, Any] = {}


class EvalTripletRequest(TripletRequest):
    model_id: str = "gemini-3.5-flash-lite"
    api_key: str | None = None


class Hunt1DRequest(BaseModel):
    domain: str = "topology"
    subtask: str = "gap_vs_connected"
    tau: float = 0.80
    max_steps: int = 5
    model_id: str = "sim-prior-heavy"
    api_key: str | None = None


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "has_env_gemini_key": bool(os.environ.get("GEMINI_API_KEY")),
        "has_atlas_outputs": (OUT_DIR / "causal_eval_results.json").exists(),
        "cache_kb": round(CACHE_PATH.stat().st_size / 1024.0, 1) if CACHE_PATH.exists() else 0.0,
    }


@app.get("/api/overview")
def overview() -> dict[str, Any]:
    manifest = _read_json(OUT_DIR / "dataset_manifest.json", {})
    evals = _read_json(OUT_DIR / "causal_eval_results.json", {})
    boundaries = _read_json(OUT_DIR / "boundary_experiments.json", {})
    heldout = _read_json(OUT_DIR / "heldout_generalization.json", [])
    pilot = _read_json(OUT_DIR / "pilot_report.json", {})
    evidence = _read_json(OUT_DIR / "evidence_calibration.json", {})
    pilot_manifest = (
        PilotManifest.model_validate_json(PILOT_MANIFEST_PATH.read_text(encoding="utf-8")).model_dump()
        if PILOT_MANIFEST_PATH.exists()
        else {"entries": []}
    )
    return {
        "manifest": manifest,
        "evals": evals,
        "boundaries": boundaries,
        "heldout": heldout,
        "pilot": pilot,
        "evidence": evidence,
        "pilot_manifest": pilot_manifest,
    }


def _build_live_family(req: TripletRequest):
    if req.domain == Domain.TOPOLOGY.value:
        return build_topology_family(0, req.subtask, req.seed, LIVE_SANDBOX_DIR, override_params=req.params)
    if req.domain == Domain.CHARTS.value:
        return build_chart_family(0, req.subtask, req.seed, LIVE_SANDBOX_DIR, override_params=req.params)
    raise HTTPException(status_code=400, detail=f"Unsupported domain: {req.domain}")


def _format_live_family(fam) -> dict[str, Any]:
    def _rel_url(img_path: str) -> str:
        p = Path(img_path)
        try:
            return "/outputs/" + str(p.relative_to(OUT_DIR)).replace("\\", "/")
        except ValueError:
            return "/" + str(p).replace("\\", "/")

    return {
        "family": fam.model_dump(mode="json"),
        "image_urls": {
            "baseline": _rel_url(fam.baseline.image_path),
            "meaningful": _rel_url(fam.meaningful.image_path),
            "nuisance": _rel_url(fam.nuisance.image_path),
        },
        "validation": {
            "baseline": validate_task(fam.baseline).model_dump(),
            "meaningful": validate_task(fam.meaningful).model_dump(),
            "nuisance": validate_task(fam.nuisance).model_dump(),
        },
    }


@app.post("/api/live-triplet")
def generate_live_triplet(req: TripletRequest) -> dict[str, Any]:
    return _format_live_family(_build_live_family(req))


@app.post("/api/eval-triplet")
def eval_live_triplet(req: EvalTripletRequest) -> dict[str, Any]:
    fam = _build_live_family(req)
    built = _format_live_family(fam)

    try:
        client = _resolve_client(req.model_id, req.api_key)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    cache = ResponseCache(CACHE_PATH)
    pa = evaluate_task_with_cache(client, fam.baseline, cache=cache)
    pb = evaluate_task_with_cache(client, fam.meaningful, cache=cache)
    pc = evaluate_task_with_cache(client, fam.nuisance, cache=cache)

    tcs = pa.is_correct and pb.is_correct
    cpr = tcs and pc.is_correct
    return {
        **built,
        "predictions": {
            "baseline": pa.model_dump(mode="json"),
            "meaningful": pb.model_dump(mode="json"),
            "nuisance": pc.model_dump(mode="json"),
        },
        "tcs_pass": tcs,
        "cpr_pass": cpr,
        "prior_bias_detected": pa.is_correct and not pb.is_correct,
        "nuisance_drift_detected": pa.is_correct and not pc.is_correct,
    }


@app.post("/api/eval-evidence")
def eval_live_evidence(req: EvalTripletRequest) -> dict[str, Any]:
    fam = _build_live_family(req)
    built = _format_live_family(fam)

    try:
        client = _resolve_client(req.model_id, req.api_key)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    cache = ResponseCache(CACHE_PATH)
    ra = evaluate_evidence_task(client, fam.baseline, cache=cache)
    rb = evaluate_evidence_task(client, fam.meaningful, cache=cache)
    rc = evaluate_evidence_task(client, fam.nuisance, cache=cache)
    summary = summarize_evidence_records([ra, rb, rc], client.model_id)
    return {
        **built,
        "evidence_records": {
            "baseline": ra.model_dump(mode="json"),
            "meaningful": rb.model_dump(mode="json"),
            "nuisance": rc.model_dump(mode="json"),
        },
        "summary": summary.model_dump(mode="json"),
    }


@app.post("/api/hunt-1d")
def run_live_hunt_1d(req: Hunt1DRequest) -> dict[str, Any]:
    try:
        client = _resolve_client(req.model_id, req.api_key)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    cache = ResponseCache(CACHE_PATH)
    return run_1d_monotonic_binary_search(
        client=client,
        output_dir=LIVE_SANDBOX_DIR,
        domain=req.domain,
        subtask=req.subtask,
        fixed_param1=2.0 if req.domain == "topology" else 0.3,
        tau=req.tau,
        max_steps=req.max_steps,
        n_trials_per_point=1,
        cache=cache,
    )


@app.post("/api/probe-upload")
async def probe_uploaded_image(
    file: UploadFile = File(...),
    question: str = Form(...),
    choices: str = Form("Yes, No"),
    expected_gt: str = Form(""),
    model_id: str = Form("gemini-3.5-flash-lite"),
    api_key: str = Form(""),
) -> dict[str, Any]:
    raw_bytes = await file.read()
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tf:
        tf.write(raw_bytes)
        tmp_path = tf.name

    choice_list = [c.strip() for c in choices.split(",") if c.strip()] or ["Yes", "No"]
    task = TaskSpec(
        task_id="custom_probe",
        family_id="custom_probe",
        domain=Domain.CHARTS,
        subtask="custom",
        condition=ConditionRole.BASELINE,
        seed=0,
        params={},
        question=question,
        answer_choices=choice_list,
        ground_truth=expected_gt.strip() or choice_list[0],
        image_path=tmp_path,
        image_sha256=hashlib.sha256(raw_bytes).hexdigest(),
    )
    try:
        client = _resolve_client(model_id, api_key)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    raw = client.query_image(task, temperature=0.0)
    parsed = normalize_choice_answer(raw, choice_list)
    return {
        "model_id": client.model_id,
        "raw_response": raw,
        "parsed_answer": parsed,
        "expected_gt": expected_gt.strip() or None,
        "is_correct": (parsed == expected_gt.strip()) if expected_gt.strip() else None,
    }
