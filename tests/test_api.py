"""Verify FastAPI endpoints backing the React dashboard."""

from fastapi.testclient import TestClient

from blindspot_hunter.api import app

client = TestClient(app)


def test_api_health_and_overview() -> None:
    r = client.get("/api/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"

    ov = client.get("/api/overview")
    assert ov.status_code == 200
    assert "manifest" in ov.json()


def test_api_live_triplet_and_validator_rejection() -> None:
    ok_resp = client.post(
        "/api/live-triplet",
        json={"domain": "topology", "subtask": "gap_vs_connected", "seed": 42, "params": {"connected": False, "gap_px": 6.0}},
    )
    assert ok_resp.status_code == 200
    assert ok_resp.json()["family"]["intervention_valid"] is True

    bad_resp = client.post(
        "/api/live-triplet",
        json={"domain": "topology", "subtask": "gap_vs_connected", "seed": 42, "params": {"connected": False, "gap_px": 0.6}},
    )
    assert bad_resp.status_code == 200
    assert bad_resp.json()["family"]["intervention_valid"] is False


def test_api_eval_and_hunt_1d_offline() -> None:
    ev = client.post(
        "/api/eval-triplet",
        json={
            "domain": "charts",
            "subtask": "close_bars",
            "seed": 11,
            "params": {"delta": 6.0, "clutter_level": 0.3},
            "model_id": "sim-prior-heavy",
        },
    )
    assert ev.status_code == 200
    assert "tcs_pass" in ev.json()
    assert "cpr_pass" in ev.json()

    h = client.post(
        "/api/hunt-1d",
        json={"domain": "topology", "subtask": "gap_vs_connected", "tau": 0.8, "max_steps": 3, "model_id": "sim-prior-heavy"},
    )
    assert h.status_code == 200
    assert "trace" in h.json()
