"""Tests for ResponseCache, answer normalization, and TCS vs CPR metrics."""

from pathlib import Path

from blindspot_hunter.cache import ResponseCache
from blindspot_hunter.interventions import build_topology_family
from blindspot_hunter.metrics import aggregate_metrics, evaluate_families
from blindspot_hunter.models import normalize_choice_answer
from blindspot_hunter.schemas import ConditionRole, ModelPrediction


def test_response_cache_roundtrip(tmp_path: Path) -> None:
    cache = ResponseCache(tmp_path / "cache.sqlite")
    assert cache.get("img1", "q1", "m1", 0.0) is None
    cache.set("img1", "q1", "m1", 0.0, "Yes")
    assert cache.get("img1", "q1", "m1", 0.0) == "Yes"


def test_answer_normalization() -> None:
    assert normalize_choice_answer("Yes.", ["Yes", "No"]) == "Yes"
    assert normalize_choice_answer("The answer is Beta", ["Alpha", "Beta", "Gamma"]) == "Beta"
    assert normalize_choice_answer("", ["Yes", "No"]) == "PARSE_ERROR"


def test_tcs_vs_cpr_distinction(tmp_path: Path) -> None:
    fam = build_topology_family(0, "gap_vs_connected", seed=77, output_dir=tmp_path)
    # A=correct, B=correct, C=WRONG -> TCS must pass, CPR must fail!
    preds = [
        ModelPrediction(
            task_id=fam.baseline.task_id,
            family_id=fam.family_id,
            model_id="m_test",
            condition=ConditionRole.BASELINE,
            domain=fam.domain,
            subtask=fam.subtask,
            raw_response=fam.baseline.ground_truth,
            parsed_answer=fam.baseline.ground_truth,
            ground_truth=fam.baseline.ground_truth,
            is_correct=True,
        ),
        ModelPrediction(
            task_id=fam.meaningful.task_id,
            family_id=fam.family_id,
            model_id="m_test",
            condition=ConditionRole.MEANINGFUL,
            domain=fam.domain,
            subtask=fam.subtask,
            raw_response=fam.meaningful.ground_truth,
            parsed_answer=fam.meaningful.ground_truth,
            ground_truth=fam.meaningful.ground_truth,
            is_correct=True,
        ),
        ModelPrediction(
            task_id=fam.nuisance.task_id,
            family_id=fam.family_id,
            model_id="m_test",
            condition=ConditionRole.NUISANCE,
            domain=fam.domain,
            subtask=fam.subtask,
            raw_response="WRONG",
            parsed_answer="WRONG",
            ground_truth=fam.nuisance.ground_truth,
            is_correct=False,
        ),
    ]
    evals = evaluate_families(preds, [fam])
    assert len(evals) == 1
    assert evals[0].tcs_pass is True
    assert evals[0].cpr_pass is False
    assert evals[0].nuisance_drift_detected is True

    summary = aggregate_metrics(evals, "m_test", "overall")
    assert summary.twin_consistency_score == 1.0
    assert summary.causal_perception_reliability == 0.0
    assert summary.nuisance_invariance == 0.0


def test_gemini_retry_and_thinking_config(tmp_path: Path, monkeypatch) -> None:
    import httpx
    from blindspot_hunter.models import GeminiVLMClient

    img = tmp_path / "dummy.png"
    img.write_bytes(b"PNGDATA")
    fam = build_topology_family(0, "gap_vs_connected", seed=12, output_dir=tmp_path)

    attempts = {"count": 0}
    captured_payloads = []

    class _FakeResp:
        def __init__(self, status_code: int, body: dict):
            self.status_code = status_code
            self._body = body
            self.headers = {}

        def raise_for_status(self) -> None:
            if self.status_code >= 400:
                req = httpx.Request("POST", "https://example.com")
                raise httpx.HTTPStatusError("err", request=req, response=httpx.Response(self.status_code, request=req))

        def json(self) -> dict:
            return self._body

    class _FakeClient:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def post(self, url, headers=None, json=None):
            attempts["count"] += 1
            captured_payloads.append(json)
            if attempts["count"] == 1:
                return _FakeResp(429, {})
            return _FakeResp(200, {"candidates": [{"content": {"parts": [{"text": "Yes"}]}}]})

    monkeypatch.setenv("BLINDSPOT_MIN_INTERVAL_SEC", "0")
    monkeypatch.setattr("blindspot_hunter.models.time.sleep", lambda _s: None)
    monkeypatch.setattr("blindspot_hunter.models.httpx.Client", _FakeClient)

    client = GeminiVLMClient(model_id="gemini-2.5-flash", api_key="test-key")
    ans = client.query_image(fam.baseline)
    assert ans == "Yes"
    assert attempts["count"] == 2
    assert captured_payloads[0]["generationConfig"]["thinkingConfig"] == {"thinkingBudget": 0}
    assert captured_payloads[0]["generationConfig"]["maxOutputTokens"] == 512
