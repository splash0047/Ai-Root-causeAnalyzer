import pytest
from fastapi.testclient import TestClient
from app import main
from app.config import settings
from app.database import PredictionLog, SessionLocal

client = TestClient(main.app)


def sample():
    return client.post("/simulate", json={
        "failure_type": "skew", "feature": "income", "n_samples": 100, "run_rca": False,
    }).json()["dataset_records"]


def test_unlabeled_drift_does_not_imply_accuracy():
    result = client.post("/rca", json={"records": sample(), "mode": "lightweight"}).json()["result"]
    assert "Feature drift" in result["root_cause"]
    assert "unknown without labels" in result["root_cause_detail"]
    assert result["is_uncertain"]


def test_drift_and_accuracy_drop_without_substitution():
    result = client.post("/rca", json={
        "records": sample(), "actuals": [1] * 100, "mode": "lightweight",
    }).json()["result"]
    assert "Feature drift" in result["root_cause"]
    assert "Accuracy drop" in result["root_cause"]


def test_rejection_is_not_a_live_weight_change():
    weights = main.rca_engine.weights.copy()
    result = client.post("/rca", json={"records": sample(), "mode": "lightweight"}).json()
    for _ in range(2):
        response = client.post("/feedback", json={"rca_id": result["rca_id"], "feedback": "rejected"})
        assert response.json()["weight_update"] is None
    assert main.rca_engine.weights == weights
    summary = client.get("/eval/metrics/eval").json()
    assert summary["metrics"]["reviewed_count"] >= 1
    assert sum(g["sample_size"] for g in summary["calibration_curve"]) == summary["metrics"]["reviewed_count"]


def test_guard_and_limits(monkeypatch):
    monkeypatch.setattr(settings, "API_KEY", "a" * 32)
    assert client.get("/health").status_code == 200
    assert client.get("/rca/history").status_code == 401
    headers = {"Authorization": "Bearer " + "a" * 32}
    assert client.get("/rca/history", headers=headers).status_code == 200
    assert client.post("/rca", content=b"x" * (2**21 + 1), headers=headers).status_code == 413
    assert client.get("/rca/history?limit=-1", headers=headers).status_code == 422
    assert client.get("/metrics?window_hours=721", headers=headers).status_code == 422


@pytest.mark.parametrize("bad", [True, "700", 1e40])
def test_features_must_be_model_safe_numbers(bad):
    record = sample()[0]
    record["age"] = bad
    response = client.post("/rca", json={"records": [record]})
    assert response.status_code == 422
    assert "input" not in response.json()["detail"][0]


def test_missing_is_a_valid_simulation():
    response = client.post("/simulate", json={"failure_type": "missing", "n_samples": 50})
    assert response.status_code == 200
    assert "Data quality" in response.json()["rca_result"]["root_cause"]
    assert client.post("/simulate", json={"failure_type": "drop", "feature": "default"}).status_code == 422


def test_ingestion_retains_metrics_without_raw_features():
    response = client.post("/ingest", json={"records": sample(), "actuals": [0, 1] * 50})
    assert response.status_code == 200
    with SessionLocal() as db:
        assert db.query(PredictionLog).order_by(PredictionLog.id.desc()).first().input_features == {}
    metrics = client.get("/metrics").json()
    assert metrics["total_predictions"] >= 100
    assert 0 <= metrics["accuracy"] <= 1 and 0 <= metrics["f1_score"] <= 1


def test_ordered_suspects():
    drift = {"drifted_features": ["a", "c", "b"], "per_feature_magnitude": {"a": .3, "c": .5, "b": .5}}
    assert main.rca_engine._get_suspect_features(drift, {}) == ["b", "c", "a"]
